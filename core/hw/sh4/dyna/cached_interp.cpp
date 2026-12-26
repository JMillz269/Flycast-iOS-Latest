/*
	Copyright 2026 flycast-ios contributors

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/

/*
	SH4 cached interpreter: runs the recompiler's optimized blocks without generating any machine code.

	It's a regular Sh4Dynarec backend. The decoder, SSA optimizer, block manager and self-modifying code detection
	are the ones used by the recompilers. The only difference is what a compiled block is made of: a list of Op records
	(plain data: a pointer to a C++ function, and its operands) instead of host instructions.

	Each function executes its op then tail-calls the function of the next one, so there's no central loop and
	the CPU predicts each op's successor separately. The few values needed by all ops (current op, SH4 context, RAM)
	are function arguments, and thus stay in host registers.
	Rules to keep it fast:
	- An op function that calls anything must be separate from the fast path (see the memory accesses), otherwise
	  the compiler has to save and restore registers on every execution.
	- Every op function ends with a NEXT() or a MUSTTAIL call.

	Memory layout of a block:
		header		guest pc and cycles, right before the first op
		ops
		end op		followed by one or two links
	A link is made of two records: the first one holds the address of the next block's first op. As long as the next
	block isn't known, this is the address of the second record (a stub), which finds or compiles it.
	The header and the link's first record hold the guest cycles at the same place so that jumping to a block
	and to a stub is the same thing (the stub's cycle count is 0).
*/
#include "build.h"

#if FEAT_SHREC != DYNAREC_NONE

#include "types.h"
#include "ngen.h"
#include "cached_interp.h"
#include "hw/sh4/sh4_core.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/sh4/sh4_interrupts.h"
#include "hw/sh4/sh4_opcode_list.h"
#include "hw/sh4/sh4_sched.h"
#include "hw/sh4/modules/mmu.h"
#include "hw/mem/addrspace.h"
#include <cstddef>
#include <cstring>

#define SHIL_MODE 1
#include "shil_canonical.h"

#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 15)
#define MUSTTAIL [[clang::musttail]]
#if !defined(__clang__)
#undef MUSTTAIL
#define MUSTTAIL [[gnu::musttail]]
#endif
#define THREADED_OPS 1
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define NOINLINE __declspec(noinline)
#define ALWAYS_INLINE __forceinline
#else
#define NOINLINE __attribute__((noinline))
#define ALWAYS_INLINE inline __attribute__((always_inline))
#endif

namespace sh4::cached
{

struct Op;

#ifdef THREADED_OPS
using OpRet = void;
#define GOTO(op) do { const Op *next_ = (op); MUSTTAIL return next_->fn(next_, ctx, ram, ramMask); } while (0)
#define TAIL(func) MUSTTAIL return func(ip, ctx, ram, ramMask)
#define EXIT() return
#else
// No guaranteed tail calls: each op returns the next one to a central loop
using OpRet = const Op *;
#define GOTO(op) return (op)
#define TAIL(func) return func(ip, ctx, ram, ramMask)
#define EXIT() return nullptr
#endif

// ip: current op
// ctx: Sh4Context
// ram: main RAM. The address of a RAM access is ram + (guest address & ramMask)
using OpFunc = OpRet (*)(const Op *ip, u8 *ctx, u8 *ram, uintptr_t ramMask);

#define OP_FUNC static OpRet
#define OP_ARGS const Op *ip, u8 *ctx, u8 *ram, uintptr_t ramMask
#define NEXT(count) GOTO(ip + (count))

struct alignas(16) Op
{
	union {
		OpFunc fn = nullptr;
		const Op *target;			// links
		const u8 *codePtr;
	};
	union {
		struct {
			u16 rd, rs1, rs2, rs3;	// offsets into Sh4Context
		};
		struct {
			u16 rd_, rs1_;
			u32 imm;
		};
		struct {
			u32 pc;					// block header, links
			u32 cycles;
		};
		struct {
			u32 arg0, arg1;
		};
		u64 args = 0;
	};
};
static_assert(sizeof(Op) == 16, "Invalid Op size");

// Immediate operands of ops that only take registers are stored at the end of the Sh4Context, which is unused.
constexpr u32 SCRATCH_OFFSET = sizeof(Sh4Context) - 4 * sizeof(u32);
static_assert(offsetof(Sh4Context, doSqWrite) + sizeof(void *) <= SCRATCH_OFFSET, "No room for the scratch registers");

template<typename T>
static ALWAYS_INLINE T& reg(u8 *ctx, u32 offset) {
	return *reinterpret_cast<T *>(ctx + offset);
}
static ALWAYS_INLINE Sh4Context& context(u8 *ctx) {
	return *reinterpret_cast<Sh4Context *>(ctx);
}

template<typename T>
static ALWAYS_INLINE T load(const u8 *p) {
	T v;
	memcpy(&v, p, sizeof(T));
	return v;
}
template<typename T>
static ALWAYS_INLINE void store(u8 *p, T v) {
	memcpy(p, &v, sizeof(T));
}

//
// Block entry and exit
//
static ALWAYS_INLINE const Op *codeToOp(DynarecCodeEntryPtr code) {
	return reinterpret_cast<const Op *>(code);
}

// Jump to the block that starts at Sh4Context::pc
OP_FUNC NOINLINE opDispatch(OP_ARGS)
{
	const Op *next = codeToOp(bm_GetCodeByVAddr(context(ctx).pc));
	context(ctx).cycle_counter -= next[-1].cycles;
	GOTO(next);
}

// The time slice is over: run the scheduler and handle interrupts
OP_FUNC NOINLINE opEndSlice(OP_ARGS)
{
	context(ctx).cycle_counter += SH4_TIMESLICE;
	UpdateSystem_INTC();
	if (!context(ctx).CpuRunning)
		EXIT();
	TAIL(opDispatch);
}

// Continue at Sh4Context::pc
OP_FUNC NOINLINE opEndBlock(OP_ARGS)
{
	if (context(ctx).cycle_counter <= 0)
		TAIL(opEndSlice);
	TAIL(opDispatch);
}

// Not compiled yet
OP_FUNC NOINLINE opCompile(OP_ARGS)
{
	rdv_FailedToFindBlock(context(ctx).pc);
	TAIL(opEndBlock);
}

// What the block manager returns for a block that isn't compiled. Same as a block: header, op
static Op failedToFindBlock[2];

struct InterpBlock : RuntimeBlockInfo
{
	// The links are only used when the mmu is off
	Op *branchLink = nullptr;
	Op *nextLink = nullptr;

	u32 Relink() override
	{
		relink(branchLink, pBranchBlock);
		relink(nextLink, pNextBlock);
		return 0;
	}

private:
	static void relink(Op *link, const RuntimeBlockInfo *block)
	{
		if (link != nullptr)
			link->target = block != nullptr ? codeToOp(block->code) : link + 1;
	}
};

// Incremented when the code buffer is cleared
static u32 generation;

// Link stub: find or compile the next block and link to it. ip[-1] is the link.
OP_FUNC NOINLINE opLink(OP_ARGS)
{
	const Op *link = ip - 1;
	const u32 pc = link->pc;
	context(ctx).pc = pc;
	const u32 curGeneration = generation;
	if (codeToOp(bm_GetCodeByVAddr(pc)) == &failedToFindBlock[1])
		rdv_FailedToFindBlock(pc);
	// This block may have been discarded while it was running. And if the code buffer has been cleared,
	// the link doesn't even exist anymore.
	if (curGeneration == generation && context(ctx).pc == pc)
	{
		RuntimeBlockInfoPtr from = bm_GetBlock((void *)link);
		RuntimeBlockInfoPtr to = bm_GetBlock(pc);
		if (from && to)
		{
			if (from->BranchBlock == pc)
				from->pBranchBlock = to.get();
			if (from->NextBlock == pc)
				from->pNextBlock = to.get();
			to->AddRef(from);
			from->Relink();
		}
	}
	TAIL(opDispatch);
}

#define FOLLOW_LINK(link) do {											\
		const Op *link_ = (link);										\
		const s32 cycles_ = context(ctx).cycle_counter;					\
		if (unlikely(cycles_ <= 0))	{									\
			context(ctx).pc = link_->pc;								\
			TAIL(opEndSlice);											\
		}																\
		const Op *target_ = link_->target;								\
		context(ctx).cycle_counter = cycles_ - target_[-1].cycles;		\
		GOTO(target_);													\
	} while (0)

OP_FUNC opJump(OP_ARGS)
{
	FOLLOW_LINK(ip + 1);
}

// Conditional branch depending on a register: ip[1] taken, ip[3] not taken
template<u32 Cond>
OP_FUNC opBranch(OP_ARGS)
{
	if (reg<u32>(ctx, ip->rd) == Cond)
		FOLLOW_LINK(ip + 1);
	else
		FOLLOW_LINK(ip + 3);
}

// Compare then conditional branch
template<auto F, u32 Cond>
OP_FUNC opCmpBranchRR(OP_ARGS)
{
	const u32 t = F(reg<u32>(ctx, ip->rs1), reg<u32>(ctx, ip->rs2));
	context(ctx).sr.T = t;
	if (t == Cond)
		FOLLOW_LINK(ip + 1);
	else
		FOLLOW_LINK(ip + 3);
}

template<auto F, u32 Cond>
OP_FUNC opCmpBranchRI(OP_ARGS)
{
	const u32 t = F(reg<u32>(ctx, ip->rs1), ip->imm);
	context(ctx).sr.T = t;
	if (t == Cond)
		FOLLOW_LINK(ip + 1);
	else
		FOLLOW_LINK(ip + 3);
}

// dt rn, bf/bt
template<u32 Cond>
OP_FUNC opDtBranch(OP_ARGS)
{
	const u32 v = reg<u32>(ctx, ip->rd) - ip->imm;
	reg<u32>(ctx, ip->rd) = v;
	const u32 t = v == 0;
	context(ctx).sr.T = t;
	if (t == Cond)
		FOLLOW_LINK(ip + 1);
	else
		FOLLOW_LINK(ip + 3);
}

// End of a loop that only waits for a value to change in RAM. If the value hasn't changed, nothing will happen until
// the end of the time slice so there's no need to loop until then.
// The final cycle count is the same as if the loop had been executed.
// ip[1] taken (loop), ip[3] not taken, ip[5...] addresses read: rs1 + imm
constexpr u32 Always = 2;
template<u32 Cond>
OP_FUNC NOINLINE opIdleBranch(OP_ARGS)
{
	if (Cond != Always && reg<u32>(ctx, ip->rd) != Cond)
		FOLLOW_LINK(ip + 3);
	const s32 cycles = context(ctx).cycle_counter;
	if (cycles > 0)
	{
		const Op *addr = ip + 5;
		const Op *end = addr + ip->rs1;
		bool isRam = true;
		for (; addr != end; addr++)
			isRam = isRam && ((reg<u32>(ctx, addr->rs1) + addr->imm) & 0x1c000000) == 0x0c000000;
		if (isRam)
		{
			const s32 loopCycles = ip->rs2;
			context(ctx).cycle_counter = cycles - (cycles + loopCycles - 1) / loopCycles * loopCycles;
		}
	}
	FOLLOW_LINK(ip + 1);
}

// Jump to a register + displacement (mmu off)
OP_FUNC opJumpReg(OP_ARGS)
{
	const u32 pc = reg<u32>(ctx, ip->rs1) + ip->imm;
	context(ctx).pc = pc;
	const s32 cycles = context(ctx).cycle_counter;
	if (unlikely(cycles <= 0))
		TAIL(opEndSlice);
	const Sh4RCB *rcb = reinterpret_cast<const Sh4RCB *>(ctx - offsetof(Sh4RCB, cntx));
	const Op *target = static_cast<const Op *>(rcb->fpcb[(pc >> 1) & FPCB_MASK]);
	context(ctx).cycle_counter = cycles - target[-1].cycles;
	GOTO(target);
}

// Same as above without links
OP_FUNC opJumpPc(OP_ARGS)
{
	context(ctx).pc = ip->pc;
	TAIL(opEndBlock);
}

template<u32 Cond>
OP_FUNC opBranchPc(OP_ARGS)
{
	context(ctx).pc = reg<u32>(ctx, ip->rd) == Cond ? ip[1].arg0 : ip[1].arg1;
	TAIL(opEndBlock);
}

OP_FUNC opJumpRegPc(OP_ARGS)
{
	context(ctx).pc = reg<u32>(ctx, ip->rs1) + ip->imm;
	TAIL(opEndBlock);
}

// End of the block after updating the status register: an interrupt might be pending
OP_FUNC NOINLINE opIntrPc(OP_ARGS)
{
	context(ctx).pc = ip->pc;
	UpdateINTC();
	TAIL(opEndBlock);
}

OP_FUNC NOINLINE opIntrReg(OP_ARGS)
{
	context(ctx).pc = reg<u32>(ctx, ip->rs1) + ip->imm;
	UpdateINTC();
	TAIL(opEndBlock);
}

//
// Checks at the start of a block. The cycles of the block are given back when they fail.
//

// Has the code been modified? arg0: code size, arg1: physical address, ip[1].codePtr: SH4 code, ip[2...]: copy
OP_FUNC NOINLINE opCodeModified(OP_ARGS)
{
	// ip is the check op. It's always the first op of the block
	context(ctx).cycle_counter += ip[-1].cycles;
	rdv_BlockCheckFail(ip->arg1);
	TAIL(opEndBlock);
}

static ALWAYS_INLINE u32 codeCopySlots(u32 size) {
	return (size + sizeof(Op) - 1) / sizeof(Op);
}

// Words: number of 64-bit words to compare, 0 if it isn't known at compile time
template<u32 Words>
OP_FUNC opCheckCode(OP_ARGS)
{
	const u8 *code = ip[1].codePtr;
	const u8 *copy = reinterpret_cast<const u8 *>(ip + 2);
	const u32 size = ip->arg0;
	// The last word overlaps the previous one if the size isn't a multiple of 8
	u64 diff = load<u64>(code + size - 8) ^ load<u64>(copy + size - 8);
	const u32 words = Words != 0 ? Words : (size + 7) / 8;
	for (u32 i = 0; i < words - 1; i++)
		diff |= load<u64>(code + i * 8) ^ load<u64>(copy + i * 8);
	if (unlikely(diff != 0))
		TAIL(opCodeModified);
	NEXT(2 + codeCopySlots(size));
}

// Less than 8 bytes
OP_FUNC opCheckSmallCode(OP_ARGS)
{
	const u8 *code = ip[1].codePtr;
	const u8 *copy = reinterpret_cast<const u8 *>(ip + 2);
	const u32 size = ip->arg0;
	u32 diff = load<u16>(code + size - 2) ^ load<u16>(copy + size - 2);
	if (size >= 4)
		diff |= load<u32>(code) ^ load<u32>(copy);
	if (unlikely(diff != 0))
		TAIL(opCodeModified);
	NEXT(3);
}

static OpFunc checkCodeFunction(u32 size)
{
	if (size < 8)
		return &opCheckSmallCode;
	switch ((size + 7) / 8)
	{
	case 1: return &opCheckCode<1>;
	case 2: return &opCheckCode<2>;
	case 3: return &opCheckCode<3>;
	case 4: return &opCheckCode<4>;
	case 5: return &opCheckCode<5>;
	case 6: return &opCheckCode<6>;
	case 7: return &opCheckCode<7>;
	case 8: return &opCheckCode<8>;
	default: return &opCheckCode<0>;
	}
}

// Is the block still mapped at the same virtual address? arg0: virtual address, arg1: physical address
OP_FUNC NOINLINE opCheckAddress(OP_ARGS)
{
	if (unlikely(context(ctx).pc != ip->arg0))
	{
		context(ctx).cycle_counter += ip[1].cycles;
		rdv_BlockCheckFail(ip->arg1);
		TAIL(opEndBlock);
	}
	NEXT(2);
}

OP_FUNC NOINLINE opCheckFpu(OP_ARGS)
{
	if (context(ctx).sr.FD == 1)
	{
		context(ctx).cycle_counter += ip->cycles;
		Do_Exception(ip->pc, Sh4Ex_FpuDisabled);
		TAIL(opEndBlock);
	}
	NEXT(1);
}

//
// Data processing
//
OP_FUNC opMovRR(OP_ARGS)
{
	reg<u32>(ctx, ip->rd) = reg<u32>(ctx, ip->rs1);
	NEXT(1);
}

OP_FUNC opMovRI(OP_ARGS)
{
	reg<u32>(ctx, ip->rd) = ip->imm;
	NEXT(1);
}

OP_FUNC opMov64(OP_ARGS)
{
	reg<u64>(ctx, ip->rd) = reg<u64>(ctx, ip->rs1);
	NEXT(1);
}

template<auto F, typename T>
OP_FUNC opUnary(OP_ARGS)
{
	const auto v = F(reg<T>(ctx, ip->rs1));
	reg<std::remove_const_t<decltype(v)>>(ctx, ip->rd) = v;
	NEXT(1);
}

template<auto F, typename T>
OP_FUNC opBinaryRR(OP_ARGS)
{
	const auto v = F(reg<T>(ctx, ip->rs1), reg<T>(ctx, ip->rs2));
	reg<std::remove_const_t<decltype(v)>>(ctx, ip->rd) = v;
	NEXT(1);
}

template<auto F>
OP_FUNC opBinaryRI(OP_ARGS)
{
	reg<u32>(ctx, ip->rd) = F(reg<u32>(ctx, ip->rs1), ip->imm);
	NEXT(1);
}

template<auto F, typename T>
OP_FUNC opTernary(OP_ARGS)
{
	const auto v = F(reg<T>(ctx, ip->rs1), reg<T>(ctx, ip->rs2), reg<T>(ctx, ip->rs3));
	reg<std::remove_const_t<decltype(v)>>(ctx, ip->rd) = v;
	NEXT(1);
}

static ALWAYS_INLINE void setPair(u8 *ctx, u32 rd, u32 rd2, u64 v)
{
	reg<u32>(ctx, rd) = (u32)v;
	reg<u32>(ctx, rd2) = (u32)(v >> 32);
}

// 2 sources, 2 destinations. rs3 is the 2nd destination.
template<auto F>
OP_FUNC opPair2(OP_ARGS)
{
	setPair(ctx, ip->rd, ip->rs3, F(reg<u32>(ctx, ip->rs1), reg<u32>(ctx, ip->rs2)));
	NEXT(1);
}

// 3 sources, 2 destinations. The 2nd destination is ip[1].rd
template<auto F>
OP_FUNC opPair3(OP_ARGS)
{
	setPair(ctx, ip->rd, ip[1].rd, F(reg<u32>(ctx, ip->rs1), reg<u32>(ctx, ip->rs2), reg<u32>(ctx, ip->rs3)));
	NEXT(2);
}

OP_FUNC opDiv1(OP_ARGS)
{
	setPair(ctx, ip->rd, ip[1].rd, shil_opcl_div1::f1::impl(reg<u32>(ctx, ip->rs1), reg<u32>(ctx, ip->rs2),
			reg<u32>(ctx, ip->rs3), &context(ctx)));
	NEXT(2);
}

OP_FUNC opFipr(OP_ARGS)
{
	reg<f32>(ctx, ip->rd) = shil_opcl_fipr::f1::impl(&reg<f32>(ctx, ip->rs1), &reg<f32>(ctx, ip->rs2));
	NEXT(1);
}

OP_FUNC opFtrv(OP_ARGS)
{
	shil_opcl_ftrv::f1::impl(&reg<f32>(ctx, ip->rd), &reg<f32>(ctx, ip->rs1), &reg<f32>(ctx, ip->rs2));
	NEXT(1);
}

OP_FUNC opFsca(OP_ARGS)
{
	shil_opcl_fsca::fsca_table::impl(&reg<f32>(ctx, ip->rd), reg<u32>(ctx, ip->rs1));
	NEXT(1);
}

OP_FUNC opFrswap(OP_ARGS)
{
	// Swap the two FPU register banks
	f32 *fr = &reg<f32>(ctx, ip->rd);
	f32 *xf = &reg<f32>(ctx, ip->rs1);
	for (u32 i = 0; i < 16; i++)
		std::swap(fr[i], xf[i]);
	NEXT(1);
}

OP_FUNC NOINLINE opSyncSr(OP_ARGS)
{
	UpdateSR();
	NEXT(1);
}

OP_FUNC NOINLINE opSyncFpscr(OP_ARGS)
{
	Sh4Context::UpdateFPSCR(&context(ctx));
	NEXT(1);
}

OP_FUNC NOINLINE opIllegal(OP_ARGS)
{
	shil_opcl_illegal::f1::impl(ip->arg0, ip->arg1);
	NEXT(1);
}

//
// Functions that can raise an SH4 exception. Bit 0 of the pc is set when in a delay slot.
//
static void raiseException(Sh4Context& ctx, SH4ThrownException& ex, u32 pc)
{
	if (pc & 1)
	{
		// Delay slot
		AdjustDelaySlotException(ex);
		pc--;
	}
	Do_Exception(pc, ex.expEvn);
	ctx.cycle_counter += 4;	// probably more is needed
}

static NOINLINE bool interpret(Sh4Context& ctx, OpCallFP *function, u16 op, u32 pc)
{
	try {
		function(&ctx, op);
		return true;
	} catch (SH4ThrownException& ex) {
		raiseException(ctx, ex, pc);
		return false;
	}
}

// Call the interpreter. arg0: opcode, arg1: pc, ip[1].fn: function, ip[1].arg0: next pc, ip[1].arg1: set it?
OP_FUNC NOINLINE opInterpret(OP_ARGS)
{
	if (ip[1].arg1)
		context(ctx).pc = ip[1].arg0;
	if (!interpret(context(ctx), reinterpret_cast<OpCallFP *>(ip[1].fn), (u16)ip->arg0, ip->arg1))
		TAIL(opDispatch);
	NEXT(2);
}

static NOINLINE bool storeQueueWriteMmu(Sh4Context& ctx, u32 addr, u32 pc)
{
	try {
		ctx.doSqWrite(addr, &ctx);
		return true;
	} catch (SH4ThrownException& ex) {
		raiseException(ctx, ex, pc);
		return false;
	}
}

OP_FUNC NOINLINE opPrefSq(OP_ARGS)
{
	context(ctx).doSqWrite(reg<u32>(ctx, ip->rs1), &context(ctx));
	NEXT(1);
}

OP_FUNC opPref(OP_ARGS)
{
	if ((reg<u32>(ctx, ip->rs1) >> 26) == 0x38)
		TAIL(opPrefSq);
	NEXT(1);
}

OP_FUNC NOINLINE opPrefMmu(OP_ARGS)
{
	const u32 addr = reg<u32>(ctx, ip->rs1);
	if ((addr >> 26) == 0x38 && !storeQueueWriteMmu(context(ctx), addr, ip->imm))
		TAIL(opDispatch);
	NEXT(1);
}

//
// Memory accesses
//

// Address operand of memory accesses
enum AddrMode {
	Disp,		// rs1 + imm
	Index,		// rs1 + rs3
	PostInc,	// rs1, then rs1 += imm
	PreDec,		// rs1 -= imm, then rs1
	Const,		// imm
};

static ALWAYS_INLINE bool isRam(u32 addr) {
	return ((addr >> 26) & 7) == 3;
}

template<AddrMode Mode>
static ALWAYS_INLINE u32 getAddress(const Op *ip, u8 *ctx)
{
	if constexpr (Mode == Const)
		return ip->imm;
	else if constexpr (Mode == Index)
		return reg<u32>(ctx, ip->rs1) + reg<u32>(ctx, ip->rs3);
	else if constexpr (Mode == Disp)
		return reg<u32>(ctx, ip->rs1) + ip->imm;
	else if constexpr (Mode == PreDec)
		return reg<u32>(ctx, ip->rs1) - ip->imm;
	else
		return reg<u32>(ctx, ip->rs1);
}

// 8 and 16-bit values are sign-extended when loaded
template<typename T>
static ALWAYS_INLINE void setLoaded(u8 *ctx, u32 rd, T v)
{
	if constexpr (sizeof(T) == 8)
		reg<u64>(ctx, rd) = v;
	else
		reg<u32>(ctx, rd) = (u32)(s32)(std::make_signed_t<T>)v;
}

template<typename T>
static ALWAYS_INLINE T getStored(u8 *ctx, u32 rs) {
	return (T)reg<std::conditional_t<sizeof(T) == 8, u64, u32>>(ctx, rs);
}

template<typename T>
static ALWAYS_INLINE void writeSlow(Sh4Context& ctx, u32 addr, T v)
{
	if (sizeof(T) >= 4 && (addr >> 26) == 0x38)
		store<T>(&ctx.sq_buffer[0].data[0] + (addr & 0x3f), v);
	else
		addrspace::writet<T>(addr, v);
}

template<typename T, AddrMode Mode>
OP_FUNC NOINLINE opReadSlow(OP_ARGS)
{
	const u32 addr = getAddress<Mode>(ip, ctx);
	setLoaded<T>(ctx, ip->rd, addrspace::readt<T>(addr));
	if constexpr (Mode == PostInc)
		reg<u32>(ctx, ip->rs1) = addr + ip->imm;
	NEXT(1);
}

template<typename T, AddrMode Mode>
OP_FUNC opRead(OP_ARGS)
{
	const u32 addr = getAddress<Mode>(ip, ctx);
	if (unlikely(!isRam(addr)))
		TAIL((opReadSlow<T, Mode>));
	setLoaded<T>(ctx, ip->rd, load<T>(ram + (addr & ramMask)));
	if constexpr (Mode == PostInc)
		reg<u32>(ctx, ip->rs1) = addr + ip->imm;
	NEXT(1);
}

// Constant address in RAM. imm: offset
template<typename T>
OP_FUNC opReadRam(OP_ARGS)
{
	setLoaded<T>(ctx, ip->rd, load<T>(ram + ip->imm));
	NEXT(1);
}

// rs2 is the value to write, except for Disp, PreDec and Const: rd
template<AddrMode Mode>
static ALWAYS_INLINE u32 valueReg(const Op *ip) {
	return Mode == Index ? ip->rs2 : ip->rd;
}

template<typename T, AddrMode Mode>
OP_FUNC NOINLINE opWriteSlow(OP_ARGS)
{
	const u32 addr = getAddress<Mode>(ip, ctx);
	if constexpr (Mode == PreDec)
		reg<u32>(ctx, ip->rs1) = addr;
	writeSlow<T>(context(ctx), addr, getStored<T>(ctx, valueReg<Mode>(ip)));
	NEXT(1);
}

template<typename T, AddrMode Mode>
OP_FUNC opWrite(OP_ARGS)
{
	const u32 addr = getAddress<Mode>(ip, ctx);
	if (unlikely(!isRam(addr)))
		TAIL((opWriteSlow<T, Mode>));
	if constexpr (Mode == PreDec)
		reg<u32>(ctx, ip->rs1) = addr;
	// This faults if there's a compiled block in this page, see bm_RamWriteAccess()
	store<T>(ram + (addr & ramMask), getStored<T>(ctx, valueReg<Mode>(ip)));
	NEXT(1);
}

template<typename T>
OP_FUNC opWriteRam(OP_ARGS)
{
	store<T>(ram + ip->imm, getStored<T>(ctx, ip->rd));
	NEXT(1);
}

// Virtual to physical address. The pc of the access is ip[1].arg0
template<u32 AccessType>
static NOINLINE bool translateSlow(Sh4Context& ctx, u32& addr, u32 pc)
{
	u32 paddr;
	const MmuError rv = mmu_data_translation<AccessType>(addr, paddr);
	if (unlikely(rv != MmuError::NONE))
	{
		ctx.pc = pc;
		DoMMUException(addr, rv, AccessType);
		return false;
	}
	addr = paddr;
	return true;
}

template<u32 AccessType>
static ALWAYS_INLINE bool translate(Sh4Context& ctx, u32& addr, u32 pc)
{
#ifdef FAST_MMU
	const u32 page = mmuAddressLUT[addr >> 12];
	if (likely(page != 0))
	{
		addr = (addr & 0xfff) | page;
		return true;
	}
#endif
	return translateSlow<AccessType>(ctx, addr, pc);
}

template<typename T, AddrMode Mode>
OP_FUNC NOINLINE opReadMmu(OP_ARGS)
{
	u32 addr = getAddress<Mode>(ip, ctx);
	if (!translate<MMU_TT_DREAD>(context(ctx), addr, ip[1].arg0))
		TAIL(opDispatch);
	if (likely(isRam(addr)))
		setLoaded<T>(ctx, ip->rd, load<T>(ram + (addr & ramMask)));
	else
		setLoaded<T>(ctx, ip->rd, addrspace::readt<T>(addr));
	NEXT(2);
}

template<typename T, AddrMode Mode>
OP_FUNC NOINLINE opWriteMmu(OP_ARGS)
{
	u32 addr = getAddress<Mode>(ip, ctx);
	if (!translate<MMU_TT_DWRITE>(context(ctx), addr, ip[1].arg0))
		TAIL(opDispatch);
	const T v = getStored<T>(ctx, valueReg<Mode>(ip));
	if (likely(isRam(addr)))
		store<T>(ram + (addr & ramMask), v);
	else
		writeSlow<T>(context(ctx), addr, v);
	NEXT(2);
}

// Physical address known in advance
template<typename T>
OP_FUNC NOINLINE opReadPhys(OP_ARGS)
{
	setLoaded<T>(ctx, ip->rd, addrspace::readt<T>(ip->imm));
	NEXT(1);
}

template<typename T>
OP_FUNC NOINLINE opWritePhys(OP_ARGS)
{
	writeSlow<T>(context(ctx), ip->imm, getStored<T>(ctx, ip->rd));
	NEXT(1);
}

//
// Compiler: SHIL -> ops
//
#define SIZED(func, size) ((size) == 1 ? &func<u8> : (size) == 2 ? &func<u16> : (size) == 4 ? &func<u32> : &func<u64>)
#define SIZED_MODE(func, size, mode) ((size) == 1 ? &func<u8, mode> : (size) == 2 ? &func<u16, mode>	\
		: (size) == 4 ? &func<u32, mode> : &func<u64, mode>)

class Compiler
{
public:
	Compiler(InterpBlock& block, Op *out) : block(block), cur(out) {}

	Op *compile(bool checkCode)
	{
		genChecks(checkCode);
		analyzeEnd();
		for (opnum = 0; opnum < block.oplist.size(); )
		{
			if (opnum == endOp)
				break;
			if (opnum == skippedOp)
				opnum++;
			else
				opnum += genOp(block.oplist[opnum]);
		}
		genEnd();

		return cur;
	}

private:
	static bool sameReg(const shil_param& p1, const shil_param& p2) {
		return p1.is_reg() && p2.is_reg() && p1._reg == p2._reg;
	}

	static bool writesReg(const shil_opcode& op, u32 reg)
	{
		if (op.op == shop_ifb || op.op == shop_sync_sr || op.op == shop_sync_fpscr || op.op == shop_illegal
				|| op.op == shop_div1)
			// might write other registers than the destination
			return true;
		return paramUses(op.rd, reg) || paramUses(op.rd2, reg);
	}

	static bool paramUses(const shil_param& param, u32 reg) {
		return param.is_reg() && (u32)param._reg <= reg && reg < param._reg + param.count();
	}

	Op& emit(OpFunc fn)
	{
		Op& op = *cur++;
		op.fn = fn;
		op.arg0 = 0;
		op.arg1 = 0;
		return op;
	}

	Op& emitImm(OpFunc fn, u32 rd, u32 rs1, u32 imm)
	{
		Op& op = emit(fn);
		op.rd_ = rd;
		op.rs1_ = rs1;
		op.imm = imm;
		return op;
	}

	Op& emitReg(OpFunc fn, u32 rd, u32 rs1, u32 rs2 = 0, u32 rs3 = 0)
	{
		Op& op = emit(fn);
		op.rd = rd;
		op.rs1 = rs1;
		op.rs2 = rs2;
		op.rs3 = rs3;
		return op;
	}

	Op& emitArgs(OpFunc fn, u32 arg0, u32 arg1)
	{
		Op& op = emit(fn);
		op.arg0 = arg0;
		op.arg1 = arg1;
		return op;
	}

	// Offset of a source register. Immediate values are first moved to a scratch register.
	u32 source(const shil_param& param, u32 index)
	{
		if (param.is_reg())
			return param.reg_offset();
		const u32 offset = SCRATCH_OFFSET + index * sizeof(u32);
		emitImm(&opMovRI, offset, 0, param.is_imm() ? param._imm : 0);
		return offset;
	}

	u32 guestPc(const shil_opcode& op, int delaySlotOffset) const {
		return block.vaddr + op.guest_offs - (op.delay_slot ? delaySlotOffset : 0);
	}

	void genChecks(bool checkCode)
	{
		if (checkCode)
		{
			// Must be the first op
			const u32 size = block.sh4_code_size;
			const u8 *code = GetMemPtr(block.addr, size);
			if (code != nullptr)
			{
				emitArgs(checkCodeFunction(size), size, block.addr);
				emit(nullptr).codePtr = code;
				memcpy((void *)cur, code, size);
				cur += codeCopySlots(size);
			}
		}
		if (mmu_enabled())
		{
			// FIXME This test shouldn't be necessary
			// However the decoder makes various assumptions about the current PC value, which are simply not
			// true in a virtualized memory model. So this can only work if virtual and phy addresses are the
			// same at compile and run times.
			emitArgs(&opCheckAddress, block.vaddr, block.addr);
			emit(nullptr).cycles = block.guest_cycles;
			if (block.has_fpu_op)
				emitArgs(&opCheckFpu, block.vaddr, block.guest_cycles);
		}
	}

	template<auto F, typename T = u32>
	u32 genUnary(const shil_opcode& op)
	{
		const u32 rs1 = source(op.rs1, 0);
		emitReg(&opUnary<F, T>, op.rd.reg_offset(), rs1);
		return 1;
	}

	template<auto F>
	u32 genBinary(const shil_opcode& op)
	{
		const u32 rs1 = source(op.rs1, 0);
		if (op.rs2.is_reg())
			emitReg(&opBinaryRR<F, u32>, op.rd.reg_offset(), rs1, op.rs2.reg_offset());
		else
			emitImm(&opBinaryRI<F>, op.rd.reg_offset(), rs1, op.rs2.is_imm() ? op.rs2._imm : 0);
		return 1;
	}

	template<auto F, typename T = f32>
	u32 genBinaryReg(const shil_opcode& op)
	{
		const u32 rs1 = source(op.rs1, 0);
		const u32 rs2 = source(op.rs2, 1);
		emitReg(&opBinaryRR<F, T>, op.rd.reg_offset(), rs1, rs2);
		return 1;
	}

	template<auto F, typename T>
	u32 genTernary(const shil_opcode& op)
	{
		const u32 rs1 = source(op.rs1, 0);
		const u32 rs2 = source(op.rs2, 1);
		const u32 rs3 = source(op.rs3, 2);
		emitReg(&opTernary<F, T>, op.rd.reg_offset(), rs1, rs2, rs3);
		return 1;
	}

	// The 2nd destination may have been optimized out
	static u32 secondDest(const shil_opcode& op) {
		return op.rd2.is_reg() ? op.rd2.reg_offset() : SCRATCH_OFFSET + 3 * sizeof(u32);
	}

	template<auto F>
	u32 genPair2(const shil_opcode& op)
	{
		const u32 rs1 = source(op.rs1, 0);
		const u32 rs2 = source(op.rs2, 1);
		emitReg(&opPair2<F>, op.rd.reg_offset(), rs1, rs2, secondDest(op));
		return 1;
	}

	u32 genPair3(const shil_opcode& op, OpFunc function)
	{
		const u32 rs1 = source(op.rs1, 0);
		const u32 rs2 = source(op.rs2, 1);
		const u32 rs3 = source(op.rs3, 2);
		emitReg(function, op.rd.reg_offset(), rs1, rs2, rs3);
		emitReg(nullptr, secondDest(op), 0);
		return 1;
	}

	// Next op if there's one that can be combined with the current one
	const shil_opcode *nextOp() const
	{
		const size_t next = opnum + 1;
		return next < block.oplist.size() && next != endOp && next != skippedOp ? &block.oplist[next] : nullptr;
	}

	// Constant address. Returns false if it can't be translated
	bool genConstAccess(const shil_opcode& op, bool write)
	{
		if (!op.rs1.is_imm() || op.rs3.is_reg())
			return false;
		const u32 addr = op.rs1._imm + (op.rs3.is_imm() ? op.rs3._imm : 0);
		void *ptr;
		bool ram;
		u32 paddr;
		if (!(write ? rdv_writeMemImmediate(addr, op.size, ptr, ram, paddr, &block)
				: rdv_readMemImmediate(addr, op.size, ptr, ram, paddr, &block)))
			return false;
		const u32 data = write ? source(op.rs2, 1) : op.rd.reg_offset();
		if (isRam(paddr))
			emitImm(write ? SIZED(opWriteRam, op.size) : SIZED(opReadRam, op.size), data, 0, paddr & RAM_MASK);
		else
			emitImm(write ? SIZED(opWritePhys, op.size) : SIZED(opReadPhys, op.size), data, 0, paddr);
		return true;
	}

	u32 genRead(const shil_opcode& op)
	{
		if (genConstAccess(op, false))
			return 1;
		const u32 rd = op.rd.reg_offset();
		const u32 base = source(op.rs1, 0);
		if (mmu_enabled())
		{
			if (op.rs3.is_reg())
				emitReg(SIZED_MODE(opReadMmu, op.size, Index), rd, base, 0, op.rs3.reg_offset());
			else
				emitImm(SIZED_MODE(opReadMmu, op.size, Disp), rd, base, op.rs3.is_imm() ? op.rs3._imm : 0);
			emitArgs(nullptr, guestPc(op, 2), 0);
			return 1;
		}
		if (op.rs3.is_reg())
		{
			emitReg(SIZED_MODE(opRead, op.size, Index), rd, base, 0, op.rs3.reg_offset());
			return 1;
		}
		const shil_opcode *next = nextOp();
		if (op.rs3.is_null() && next != nullptr && next->op == shop_add
				&& sameReg(next->rd, op.rs1) && sameReg(next->rs1, op.rs1) && next->rs2.is_imm()
				&& !paramUses(op.rd, op.rs1._reg))
		{
			emitImm(SIZED_MODE(opRead, op.size, PostInc), rd, base, next->rs2._imm);
			return 2;
		}
		emitImm(SIZED_MODE(opRead, op.size, Disp), rd, base, op.rs3.is_imm() ? op.rs3._imm : 0);
		return 1;
	}

	u32 genWrite(const shil_opcode& op)
	{
		if (genConstAccess(op, true))
			return 1;
		const u32 base = source(op.rs1, 0);
		const u32 data = source(op.rs2, 1);
		if (mmu_enabled())
		{
			if (op.rs3.is_reg())
				emitReg(SIZED_MODE(opWriteMmu, op.size, Index), 0, base, data, op.rs3.reg_offset());
			else
				emitImm(SIZED_MODE(opWriteMmu, op.size, Disp), data, base, op.rs3.is_imm() ? op.rs3._imm : 0);
			emitArgs(nullptr, guestPc(op, 2), 0);
			return 1;
		}
		if (op.rs3.is_reg())
			emitReg(SIZED_MODE(opWrite, op.size, Index), 0, base, data, op.rs3.reg_offset());
		else
			emitImm(SIZED_MODE(opWrite, op.size, Disp), data, base, op.rs3.is_imm() ? op.rs3._imm : 0);
		return 1;
	}

	u32 genSub(const shil_opcode& op)
	{
		if (endOp == opnum + 1 && op.rs2.is_imm() && sameReg(op.rd, op.rs1))
		{
			const shil_opcode& cmp = block.oplist[endOp];
			if (cmp.op == shop_seteq && sameReg(cmp.rs1, op.rd) && cmp.rs2.is_imm() && cmp.rs2._imm == 0)
			{
				// dt rn, bf: done by the end op
				dtOp = opnum;
				return 1;
			}
		}
		const shil_opcode *next = nextOp();
		if (!mmu_enabled() && op.rs2.is_imm() && sameReg(op.rd, op.rs1)
				&& next != nullptr && next->op == shop_writem && sameReg(next->rs1, op.rd)
				&& next->rs3.is_null() && next->rs2.is_reg())
		{
			emitImm(SIZED_MODE(opWrite, next->size, PreDec), next->rs2.reg_offset(), op.rd.reg_offset(), op.rs2._imm);
			return 2;
		}
		return genBinary<shil_opcl_sub::f1::impl>(op);
	}

	// Returns the number of SHIL ops handled
	u32 genOp(const shil_opcode& op)
	{
		switch (op.op)
		{
		case shop_ifb:
			emitArgs(&opInterpret, op.rs3._imm, guestPc(op, 1));
			emitArgs(reinterpret_cast<OpFunc>(OpDesc[op.rs3._imm]->oph), op.rs2._imm, op.rs1._imm);
			return 1;

		case shop_mov32:
			if (op.rs1.is_imm())
				emitImm(&opMovRI, op.rd.reg_offset(), 0, op.rs1._imm);
			else
				emitReg(&opMovRR, op.rd.reg_offset(), op.rs1.reg_offset());
			return 1;
		case shop_mov64:
			emitReg(&opMov64, op.rd.reg_offset(), op.rs1.reg_offset());
			return 1;
		case shop_jcond:
		case shop_jdyn:
			if (op.rs2.is_imm() && op.rs2._imm != 0)
				emitImm(&opBinaryRI<shil_opcl_add::f1::impl>, op.rd.reg_offset(), source(op.rs1, 0), op.rs2._imm);
			else
				emitReg(&opMovRR, op.rd.reg_offset(), source(op.rs1, 0));
			return 1;

		case shop_readm: return genRead(op);
		case shop_writem: return genWrite(op);

		case shop_sync_sr:
			emit(&opSyncSr);
			return 1;
		case shop_sync_fpscr:
			emit(&opSyncFpscr);
			return 1;
		case shop_pref:
			{
				const u32 rs1 = source(op.rs1, 0);
				if (mmu_enabled())
					emitImm(&opPrefMmu, 0, rs1, guestPc(op, 1));
				else
					emitReg(&opPref, 0, rs1);
			}
			return 1;
		case shop_illegal:
			emitArgs(&opIllegal, op.rs1._imm, op.rs2._imm);
			return 1;

		case shop_and: return genBinary<shil_opcl_and::f1::impl>(op);
		case shop_or: return genBinary<shil_opcl_or::f1::impl>(op);
		case shop_xor: return genBinary<shil_opcl_xor::f1::impl>(op);
		case shop_add: return genBinary<shil_opcl_add::f1::impl>(op);
		case shop_sub: return genSub(op);
		case shop_shl: return genBinary<shil_opcl_shl::f1::impl>(op);
		case shop_shr: return genBinary<shil_opcl_shr::f1::impl>(op);
		case shop_sar: return genBinary<shil_opcl_sar::f1::impl>(op);
		case shop_ror: return genBinary<ror>(op);
		case shop_shld: return genBinary<shil_opcl_shld::f1::impl>(op);
		case shop_shad: return genBinary<shad>(op);
		case shop_mul_u16: return genBinary<shil_opcl_mul_u16::f1::impl>(op);
		case shop_mul_s16: return genBinary<shil_opcl_mul_s16::f1::impl>(op);
		case shop_mul_i32: return genBinary<shil_opcl_mul_i32::f1::impl>(op);
		case shop_test: return genBinary<shil_opcl_test::f1::impl>(op);
		case shop_seteq: return genBinary<shil_opcl_seteq::f1::impl>(op);
		case shop_setge: return genBinary<shil_opcl_setge::f1::impl>(op);
		case shop_setgt: return genBinary<shil_opcl_setgt::f1::impl>(op);
		case shop_setae: return genBinary<shil_opcl_setae::f1::impl>(op);
		case shop_setab: return genBinary<shil_opcl_setab::f1::impl>(op);
		case shop_setpeq: return genBinary<shil_opcl_setpeq::f1::impl>(op);
		case shop_xtrct: return genBinary<shil_opcl_xtrct::f1::impl>(op);

		case shop_not: return genUnary<shil_opcl_not::f1::impl>(op);
		case shop_neg: return genUnary<shil_opcl_neg::f1::impl>(op);
		case shop_swaplb: return genUnary<shil_opcl_swaplb::f1::impl>(op);
		case shop_ext_s8: return genUnary<shil_opcl_ext_s8::f1::impl>(op);
		case shop_ext_s16: return genUnary<shil_opcl_ext_s16::f1::impl>(op);

		case shop_mul_u64: return genPair2<shil_opcl_mul_u64::f1::impl>(op);
		case shop_mul_s64: return genPair2<mulS64>(op);
		case shop_rocl: return genPair2<shil_opcl_rocl::f1::impl>(op);
		case shop_rocr: return genPair2<shil_opcl_rocr::f1::impl>(op);
		case shop_negc: return genPair2<shil_opcl_negc::f1::impl>(op);
		case shop_adc: return genPair3(op, &opPair3<shil_opcl_adc::f1::impl>);
		case shop_sbc: return genPair3(op, &opPair3<shil_opcl_sbc::f1::impl>);
		case shop_div32u: return genPair3(op, &opPair3<shil_opcl_div32u::f1::impl>);
		case shop_div32s: return genPair3(op, &opPair3<shil_opcl_div32s::f1::impl>);
		case shop_div1: return genPair3(op, &opDiv1);
		case shop_div32p2: return genTernary<shil_opcl_div32p2::f1::impl, u32>(op);

		case shop_fadd: return genBinaryReg<shil_opcl_fadd::f1::impl>(op);
		case shop_fsub: return genBinaryReg<shil_opcl_fsub::f1::impl>(op);
		case shop_fmul: return genBinaryReg<shil_opcl_fmul::f1::impl>(op);
		case shop_fdiv: return genBinaryReg<shil_opcl_fdiv::f1::impl>(op);
		case shop_fseteq: return genBinaryReg<shil_opcl_fseteq::f1::impl>(op);
		case shop_fsetgt: return genBinaryReg<shil_opcl_fsetgt::f1::impl>(op);
		case shop_fmac: return genTernary<shil_opcl_fmac::f1::impl, f32>(op);
		case shop_fabs: return genUnary<shil_opcl_fabs::f1::impl, f32>(op);
		case shop_fneg: return genUnary<shil_opcl_fneg::f1::impl, f32>(op);
		case shop_fsqrt: return genUnary<shil_opcl_fsqrt::f1::impl, f32>(op);
		case shop_fsrra: return genUnary<shil_opcl_fsrra::f1::impl, f32>(op);
		case shop_cvt_f2i_t: return genUnary<shil_opcl_cvt_f2i_t::f1::impl, f32>(op);
		case shop_cvt_i2f_n: return genUnary<shil_opcl_cvt_i2f_n::f1::impl>(op);
		case shop_cvt_i2f_z: return genUnary<shil_opcl_cvt_i2f_z::f1::impl>(op);

		case shop_fipr:
			emitReg(&opFipr, op.rd.reg_offset(), op.rs1.reg_offset(), op.rs2.reg_offset());
			return 1;
		case shop_ftrv:
			emitReg(&opFtrv, op.rd.reg_offset(), op.rs1.reg_offset(), op.rs2.reg_offset());
			return 1;
		case shop_fsca:
			emitReg(&opFsca, op.rd.reg_offset(), source(op.rs1, 0));
			return 1;
		case shop_frswap:
			emitReg(&opFrswap, op.rd.reg_offset(), op.rs1.reg_offset());
			return 1;

		default:
			ERROR_LOG(DYNAREC, "Unsupported SHIL op: %s", shil_opcode_name(op.op));
			die("Cached interpreter: unsupported SHIL op");
			return 1;
		}
	}

	// Same as the canonical implementations but these have signed arguments, or are undefined for some values
	static u32 ror(u32 v, u32 count) {
		return (v >> (count & 31)) | (v << (-count & 31));
	}
	static u32 shad(u32 v, u32 count) {
		return shil_opcl_shad::f1::impl((s32)v, count);
	}
	static u64 mulS64(u32 a, u32 b) {
		return shil_opcl_mul_s64::f1::impl((s32)a, (s32)b);
	}

	//
	// End of block
	//
	Op *emitLink(u32 pc)
	{
		Op *link = &emitArgs(nullptr, pc, 0);
		emit(&opLink);
		link->target = link + 1;
		return link;
	}

	static bool isCompare(const shil_opcode& op)
	{
		switch (op.op)
		{
		case shop_test:
		case shop_seteq:
		case shop_setge:
		case shop_setgt:
		case shop_setae:
		case shop_setab:
			return op.rd.is_reg() && op.rd._reg == reg_sr_T && op.rs1.is_reg() && (op.rs2.is_reg() || op.rs2.is_imm());
		default:
			return false;
		}
	}

	// Find what can be done by the end op
	void analyzeEnd()
	{
		const int cls = BET_GET_CLS(block.BlockType);
		const std::vector<shil_opcode>& ops = block.oplist;
		if (cls == BET_CLS_Dynamic || (cls == BET_CLS_COND && block.has_jcond))
		{
			// The jump address or condition is saved before the delay slot instruction.
			// This isn't needed if that instruction doesn't change it.
			for (size_t i = ops.size(); i-- > 0; )
			{
				if (ops[i].op != shop_jdyn && ops[i].op != shop_jcond)
					continue;
				if (!ops[i].rs1.is_reg())
					break;
				bool modified = false;
				for (size_t j = i + 1; j < ops.size() && !modified; j++)
					modified = writesReg(ops[j], ops[i].rs1._reg);
				if (!modified)
				{
					skippedOp = i;
					endReg = ops[i].rs1.reg_offset();
					endDisp = ops[i].rs2.is_imm() ? ops[i].rs2._imm : 0;
				}
				break;
			}
		}
		else if (cls == BET_CLS_COND)
			endReg = offsetof(Sh4Context, sr.T);

		if (mmu_enabled() || cls == BET_CLS_Dynamic || block.BlockType == BET_StaticIntr)
			return;
		if (analyzeIdleLoop() || cls != BET_CLS_COND)
			return;
		if (endReg == offsetof(Sh4Context, sr.T) && !ops.empty())
		{
			// Combine compare and branch.
			size_t last = ops.size() - 1;
			if (last == skippedOp && last > 0)
				last--;
			if (last != skippedOp && isCompare(ops[last]))
				endOp = last;
		}
	}

	// Is it a loop that reads memory until a value changes?
	bool analyzeIdleLoop()
	{
		if (block.BranchBlock != block.vaddr || block.guest_cycles > 0xffff)
			return false;
		// Registers changed by the loop must be set before being used. If so, all iterations are identical.
		bool written[sh4_reg_count] {};
		bool usedFirst[sh4_reg_count] {};
		for (const shil_opcode& op : block.oplist)
		{
			switch (op.op)
			{
			case shop_readm:
			case shop_mov32:
			case shop_jcond:
			case shop_and:
			case shop_or:
			case shop_xor:
			case shop_not:
			case shop_add:
			case shop_sub:
			case shop_neg:
			case shop_shl:
			case shop_shr:
			case shop_sar:
			case shop_ror:
			case shop_swaplb:
			case shop_shld:
			case shop_shad:
			case shop_ext_s8:
			case shop_ext_s16:
			case shop_test:
			case shop_seteq:
			case shop_setge:
			case shop_setgt:
			case shop_setae:
			case shop_setab:
			case shop_setpeq:
			case shop_xtrct:
				break;
			default:
				return false;
			}
			for (const shil_param *param : { &op.rs1, &op.rs2, &op.rs3 })
				if (param->is_reg())
					for (u32 i = 0; i < param->count(); i++)
						if (!written[param->_reg + i])
							usedFirst[param->_reg + i] = true;
			for (const shil_param *param : { &op.rd, &op.rd2 })
				if (param->is_reg())
					for (u32 i = 0; i < param->count(); i++)
						written[param->_reg + i] = true;
		}
		for (u32 i = 0; i < sh4_reg_count; i++)
			if (written[i] && usedFirst[i])
				return false;
		// The addresses are checked at the end of the loop, so the registers must still have the same value.
		idleReads.clear();
		for (const shil_opcode& op : block.oplist)
		{
			if (op.op != shop_readm)
				continue;
			if (op.rs3.is_reg())
				return false;
			const u32 disp = op.rs3.is_imm() ? op.rs3._imm : 0;
			if (op.rs1.is_imm())
			{
				if (!isRam(op.rs1._imm + disp))
					return false;
			}
			else
			{
				if (written[op.rs1._reg])
					return false;
				idleReads.emplace_back(op.rs1.reg_offset(), disp);
			}
		}
		idleLoop = true;
		return true;
	}

	template<u32 Cond>
	OpFunc compareBranch(const shil_opcode& op)
	{
		const bool imm = op.rs2.is_imm();
		switch (op.op)
		{
#define CMP_BRANCH(name) case shop_##name: return imm ? &opCmpBranchRI<shil_opcl_##name::f1::impl, Cond> \
				: &opCmpBranchRR<shil_opcl_##name::f1::impl, Cond>;
		CMP_BRANCH(test)
		CMP_BRANCH(seteq)
		CMP_BRANCH(setge)
		CMP_BRANCH(setgt)
		CMP_BRANCH(setae)
		CMP_BRANCH(setab)
#undef CMP_BRANCH
		default:
			die("Invalid compare op");
			return nullptr;
		}
	}

	void genIdleLoop(OpFunc function)
	{
		emitReg(function, endReg, idleReads.size(), block.guest_cycles);
		block.branchLink = emitLink(block.BranchBlock);
		block.nextLink = emitLink(block.NextBlock);
		for (const auto& [rs1, disp] : idleReads)
			emitImm(nullptr, 0, rs1, disp);
	}

	void genEnd()
	{
		const bool mmu = mmu_enabled();
		const u32 cond = block.BlockType & 1;

		switch (block.BlockType)
		{
		case BET_StaticJump:
		case BET_StaticCall:
			if (mmu)
				emitArgs(&opJumpPc, block.BranchBlock, 0);
			else if (idleLoop)
				genIdleLoop(&opIdleBranch<Always>);
			else
			{
				emit(&opJump);
				block.branchLink = emitLink(block.BranchBlock);
			}
			break;

		case BET_Cond_0:
		case BET_Cond_1:
			if (mmu)
			{
				emitReg(cond ? &opBranchPc<1> : &opBranchPc<0>, endReg, 0);
				emitArgs(nullptr, block.BranchBlock, block.NextBlock);
				break;
			}
			if (idleLoop)
			{
				genIdleLoop(cond ? &opIdleBranch<1> : &opIdleBranch<0>);
				break;
			}
			if (endOp != NoOp)
			{
				const shil_opcode& op = block.oplist[endOp];
				if (dtOp != NoOp)
					emitImm(cond ? &opDtBranch<1> : &opDtBranch<0>, op.rs1.reg_offset(), 0, block.oplist[dtOp].rs2._imm);
				else if (op.rs2.is_imm())
					emitImm(cond ? compareBranch<1>(op) : compareBranch<0>(op), 0, op.rs1.reg_offset(), op.rs2._imm);
				else
					emitReg(cond ? compareBranch<1>(op) : compareBranch<0>(op), 0, op.rs1.reg_offset(), op.rs2.reg_offset());
			}
			else
				emitReg(cond ? &opBranch<1> : &opBranch<0>, endReg, 0);
			block.branchLink = emitLink(block.BranchBlock);
			block.nextLink = emitLink(block.NextBlock);
			break;

		case BET_DynamicJump:
		case BET_DynamicCall:
		case BET_DynamicRet:
			emitImm(mmu ? &opJumpRegPc : &opJumpReg, 0, endReg, endDisp);
			break;

		case BET_StaticIntr:
			emitArgs(&opIntrPc, block.NextBlock, 0);
			break;
		case BET_DynamicIntr:
			emitImm(&opIntrReg, 0, endReg, endDisp);
			break;

		default:
			die("Invalid block end type");
			break;
		}
	}

	static constexpr size_t NoOp = (size_t)-1;

	InterpBlock& block;
	Op *cur;
	size_t opnum = 0;
	size_t skippedOp = NoOp;	// jdyn or jcond that isn't needed
	size_t endOp = NoOp;		// last op, combined with the branch
	size_t dtOp = NoOp;			// decrement combined with the last op
	u32 endReg = offsetof(Sh4Context, jdyn);
	u32 endDisp = 0;
	bool idleLoop = false;
	std::vector<std::pair<u32, u32>> idleReads;
};

class CachedInterpreter : public Sh4Dynarec
{
public:
	void init(Sh4Context& sh4ctx, Sh4CodeBuffer& codeBuffer) override
	{
		this->sh4ctx = &sh4ctx;
		this->codeBuffer = &codeBuffer;
		failedToFindBlock[1].fn = &opCompile;
		rdv_SetFailedToFindBlockHandler(reinterpret_cast<void (*)()>(&failedToFindBlock[1]));
	}

	void compile(RuntimeBlockInfo *block, bool smcChecks, bool optimise) override
	{
		Op *header = static_cast<Op *>(codeBuffer->get());
		header->fn = nullptr;
		header->pc = block->vaddr;
		header->cycles = block->guest_cycles;
		Op *start = header + 1;
		Compiler compiler(static_cast<InterpBlock&>(*block), start);
		const Op *end = compiler.compile(smcChecks);

		block->code = reinterpret_cast<DynarecCodeEntryPtr>(start);
		block->host_code_size = (u32)((end - start) * sizeof(Op));
		const u32 size = (u32)((end - header) * sizeof(Op));
		verify(size <= codeBuffer->getFreeSpace());
		codeBuffer->advance(size);
	}

	void reset() override {
		generation++;
	}

	void mainloop(void *) override
	{
		u8 *ctx = reinterpret_cast<u8 *>(sh4ctx);
		if (!sh4ctx->CpuRunning)
			return;
#ifdef THREADED_OPS
		opDispatch(nullptr, ctx, &mem_b[0], RAM_MASK);
#else
		const Op *op = opDispatch(nullptr, ctx, &mem_b[0], RAM_MASK);
		while (op != nullptr)
			op = op->fn(op, ctx, &mem_b[0], RAM_MASK);
#endif
	}

	// Never needed: memory accesses don't rely on faults, except for write-protected RAM, and SH4 exceptions
	// are handled by the ops that raise them.
	void handleException(host_context_t& context) override {
	}
	bool rewrite(host_context_t& context, void *faultAddress) override {
		return false;
	}

	RuntimeBlockInfo *allocateBlock() override {
		return new InterpBlock();
	}

	// All ops are implemented here
	void canonStart(const shil_opcode *op) override {}
	void canonParam(const shil_opcode *op, const shil_param *param, CanonicalParamType paramType) override {}
	void canonCall(const shil_opcode *op, void *function) override {}
	void canonFinish(const shil_opcode *op) override {}

private:
	Sh4Context *sh4ctx = nullptr;
	Sh4CodeBuffer *codeBuffer = nullptr;
};

} // namespace sh4::cached

Sh4Dynarec *getSh4CachedInterpreter()
{
	static sh4::cached::CachedInterpreter instance;
	return &instance;
}

#endif	// FEAT_SHREC != DYNAREC_NONE
