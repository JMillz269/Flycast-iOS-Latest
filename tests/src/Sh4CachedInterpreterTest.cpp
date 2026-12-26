/*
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
#include "build.h"

#if FEAT_SHREC != DYNAREC_NONE
#include "sh4_ops.h"
#include "cfg/option.h"
#include "emulator.h"
#include "hw/sh4/dyna/ngen.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/sh4/sh4_sched.h"
#include "oslib/oslib.h"

class Sh4CachedInterpreterTest : public Sh4OpTest {
protected:
	void SetUp() override
	{
		if (!addrspace::reserve())
			die("addrspace::reserve failed");
		os_InstallFaultHandler();
		emu.init();
		mem_map_default();
		config::DynarecEnabled = true;
		config::CachedInterpreter = true;
		emu.dc_reset(true);
		ctx = &p_sh4rcb->cntx;
		sh4 = emu.getSh4Executor();
		stopEvent = sh4_sched_register(0, [](int, int, int, void *arg) {
			((Sh4CachedInterpreterTest *)arg)->sh4->Stop();
			return 0;
		}, this);
	}
	void TearDown() override
	{
		sh4_sched_unregister(stopEvent);
		config::CachedInterpreter = false;
		os_UninstallFaultHandler();
	}

	void PrepareOp(u16 op, u16 op2 = 0, u16 op3 = 0) override {
		Prepare({ op, op2, op3 });
	}

	// Blocks can't be stopped after a given number of instructions so the code ends with an infinite loop
	void Prepare(std::vector<u16> code)
	{
		while (!code.empty() && code.back() == 0)
			code.pop_back();
		code.push_back(0xaffe);	// bra pc
		code.push_back(0x0009);	// nop
		for (size_t i = 0; i < code.size(); i++)
			addrspace::write16(START_PC + i * 2, code[i]);
	}

	void RunOp(int numOp = 1) override {
		Run(START_PC, SH4_TIMESLICE);
	}

	void Run(u32 pc, int cycles)
	{
		ctx->pc = pc;
		ctx->cycle_counter = SH4_TIMESLICE;
		sh4->ResetCache();
		sh4_sched_request(stopEvent, cycles);
		sh4->Start();
		ASSERT_FALSE(Sh4Recompiler::Instance->isJitActive());
		sh4->Run();
	}

	int stopEvent = -1;
};

#define CACHED_INTERP_TEST(name) TEST_F(Sh4CachedInterpreterTest, name) { Sh4OpTest::name(); }

CACHED_INTERP_TEST(MovRmRnTest)
CACHED_INTERP_TEST(MovImmRnTest)
CACHED_INTERP_TEST(MovMiscTest)
CACHED_INTERP_TEST(LoadTest)
CACHED_INTERP_TEST(LoadTest2)
CACHED_INTERP_TEST(StoreTest)
CACHED_INTERP_TEST(StoreTest2)
CACHED_INTERP_TEST(ArithmeticTest)
CACHED_INTERP_TEST(MulDivTest)
CACHED_INTERP_TEST(CmpTest)
CACHED_INTERP_TEST(StatusRegTest)
CACHED_INTERP_TEST(FloatingPointTest)
CACHED_INTERP_TEST(DoubleFloatingPointTest)

TEST_F(Sh4CachedInterpreterTest, LoopAndLinkTest)
{
	ClearRegs();
	Prepare({
		0xe064,		// mov #100, r0
		0xe100,		// mov #0, r1
		0x7103,		// add #3, r1
		0x4010,		// dt r0
		0x8bfc,		// bf -4
	});
	Run(START_PC, SH4_TIMESLICE * 10);
	ASSERT_EQ(r(0), 0u);
	ASSERT_EQ(r(1), 300u);
	ASSERT_EQ(ctx->sr.T, 1u);
	AssertState();
}

// The code of a loop is modified by itself, in a page that is initially write-protected
TEST_F(Sh4CachedInterpreterTest, SelfModifyingCodeTest)
{
	constexpr u32 CODE = 0x8c020000;
	ClearRegs();
	static const u16 code[] = {
		0xe20a,		// mov #10, r2
		0x7101,		// add #1, r1		<- replaced by add #2, r1
		0x2301,		// mov.w r0, @r3
		0x4210,		// dt r2
		0x8bfb,		// bf -5
		0xaffe,		// bra pc
		0x0009,		// nop
	};
	for (size_t i = 0; i < std::size(code); i++)
		addrspace::write16(CODE + i * 2, code[i]);
	r(0) = 0x7102;		// add #2, r1
	r(1) = 0;
	r(3) = CODE + 2;
	Run(CODE, SH4_TIMESLICE * 10);
	ASSERT_EQ(r(2), 0u);
	ASSERT_EQ(r(1), 1u + 9 * 2);
}

// A loop waiting for a value in RAM ends the time slice early but must see the change
TEST_F(Sh4CachedInterpreterTest, IdleLoopTest)
{
	constexpr u32 FLAG = 0x8c030000;
	ClearRegs();
	addrspace::write32(FLAG, 0);
	r(1) = FLAG;
	r(3) = 0;
	Prepare({
		0x6012,		// mov.l @r1, r0
		0x2008,		// tst r0, r0
		0x89fc,		// bt -4
		0xe32a,		// mov #42, r3
	});
	const int event = sh4_sched_register(0, [](int, int, int, void *) {
		addrspace::write32(FLAG, 1234);
		return 0;
	});
	sh4_sched_request(event, SH4_TIMESLICE * 20);
	const u64 start = sh4_sched_now64();
	Run(START_PC, SH4_TIMESLICE * 10);
	ASSERT_EQ(r(3), 0u);
	// the elapsed time must be correct
	ASSERT_LE(sh4_sched_now64() - start, (u64)SH4_TIMESLICE * 12);
	Run(START_PC, SH4_TIMESLICE * 20);
	ASSERT_EQ(r(0), 1234u);
	ASSERT_EQ(r(3), 42u);
	sh4_sched_unregister(event);
}
#endif
