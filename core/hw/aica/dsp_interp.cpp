//
// Audio Overload SDK
//
// Copyright (c) 2007-2009 R. Belmont and Richard Bannister, and others.
// All rights reserved.
//

#include "build.h"
#include "dsp.h"
#include "aica.h"
#include "aica_if.h"

#include <algorithm>

namespace aica::dsp
{

// Used when the recompiler isn't available.
// The program is decoded once when it changes, then executed for each sample.

struct Step
{
	enum : u16 {
		Nop = 1 << 0,		// empty instruction
		InputUsed = 1 << 1,
		Iwt = 1 << 2,
		Zero = 1 << 3,
		BSel = 1 << 4,
		NegB = 1 << 5,
		XSel = 1 << 6,
		Yrl = 1 << 7,
		Shifted2x = 1 << 8,
		Saturate = 1 << 9,
		// Less common, all tested at once
		Twt = 1 << 10,
		Frcl = 1 << 11,
		Mwt = 1 << 12,
		Mrd = 1 << 13,
		Adrl = 1 << 14,
		Ewt = 1 << 15,
		Output = Twt | Frcl | Mwt | Mrd | Adrl | Ewt,
	};
	u16 flags;
	u8 tra;
	u8 twa;
	const s32 *input;
	u8 inputShift;
	u8 ysel;
	u8 iwa;
	u8 ewa;
	u8 masa;
	bool shift3;
	bool table;
	bool adreb;
	bool nxadr;
};

static Step steps[128];
static u32 stepCount;

void interpreterDecode()
{
	static const s32 zero = 0;

	stepCount = 0;
	for (u32 i = 0; i < std::size(steps); i++)
	{
		const u32 *mpro = &DSPData->MPRO[i * 4];
		Step& step = steps[i];
		step = {};
		if (mpro[0] == 0 && mpro[1] == 0 && mpro[2] == 0 && mpro[3] == 0)
		{
			step.flags = Step::Nop;
			continue;
		}
		Instruction op;
		DecodeInst(mpro, &op);

		step.tra = op.TRA;
		step.twa = op.TWA;
		if (op.IRA <= 0x1f) {
			step.input = &state.MEMS[op.IRA];
		}
		else if (op.IRA <= 0x2F) {
			step.input = &state.MIXS[op.IRA - 0x20];			// MIXS is 20 bit
			step.inputShift = 4;
		}
		else if (op.IRA <= 0x31) {
			step.input = (const s32 *)&DSPData->EXTS[op.IRA - 0x30];	// EXTS is 16 bits
			step.inputShift = 8;
		}
		else {
			step.input = &zero;
		}
		step.ysel = op.YSEL;
		step.iwa = op.IWA;
		step.ewa = op.EWA;
		step.masa = op.MASA;
		step.shift3 = op.SHIFT == 3;
		step.table = op.TABLE;
		step.adreb = op.ADREB;
		step.nxadr = op.NXADR;

		u32 flags = 0;
		if (op.XSEL || op.YRL || (op.ADRL && op.SHIFT != 3))
			flags |= Step::InputUsed;
		if (op.IWT)
			flags |= Step::Iwt;
		if (op.ZERO)
			flags |= Step::Zero;
		if (op.BSEL)
			flags |= Step::BSel;
		if (op.NEGB)
			flags |= Step::NegB;
		if (op.XSEL)
			flags |= Step::XSel;
		if (op.YRL)
			flags |= Step::Yrl;
		if (op.SHIFT == 1 || op.SHIFT == 2)
			flags |= Step::Shifted2x;
		if (op.SHIFT < 2)
			flags |= Step::Saturate;
		if (op.TWT)
			flags |= Step::Twt;
		if (op.FRCL)
			flags |= Step::Frcl;
		if (i & 1)
		{
			// memory only allowed on odd. DoA inserts NOPs on even
			if (op.MWT)
				flags |= Step::Mwt;
			if (op.MRD)
				flags |= Step::Mrd;
		}
		if (op.ADRL)
			flags |= Step::Adrl;
		if (op.EWT)
			flags |= Step::Ewt;
		step.flags = flags;
		if (flags & (Step::Iwt | Step::Twt | Step::Mwt | Step::Mrd | Step::Ewt))
			// Whatever is after the last step that has a lasting effect can be ignored
			stepCount = i + 1;
	}
}

static inline u16 pack(s32 val)
{
#if defined(__GNUC__) || defined(__clang__)
	// Same as PACK() without the loop
	const u32 sign = (val >> 23) & 1;
	const u32 temp = ((u32)val ^ ((u32)val << 1)) & 0xFFFFFF;
	const u32 exponent = std::min(__builtin_clz(temp | 1) - 8, 12);
	const u32 mantissa = ((s32)((u32)val << std::min(exponent, 11u)) >> 11) & 0x7FF;

	return (u16)((sign << 15) | (exponent << 11) | mantissa);
#else
	return PACK(val);
#endif
}

void interpreterStep()
{
	s32 ACC = 0;		//26 bit
	// Values read in the last steps are used by the first steps of the next sample
	int (&MEMVAL)[4] = state.MEMVAL;
	s32 FRC_REG = 0;	//13 bit
	s32 Y_REG = 0;		//24 bit
	u32 ADRS_REG = 0;	//13 bit
	const u32 MDEC_CT = state.MDEC_CT;

	for (u32 i = 0; i < stepCount; i++)
	{
		const Step& step = steps[i];
		const u32 flags = step.flags;

		if (flags & Step::Nop)
		{
			// Empty instruction shortcut
			const s32 X = state.TEMP[MDEC_CT & 0x7F];
			ACC = (((s64)X * (s64)FRC_REG) >> 12) + X;
			continue;
		}

		// operations are done at 24 bit precision

		s32 INPUTS = 0;		//24 bit
		if (flags & Step::InputUsed)
			INPUTS = *step.input << step.inputShift;

		if (flags & Step::Iwt)
			state.MEMS[step.iwa] = MEMVAL[i & 3];	// MEMVAL was selected in previous MRD

		// Operand sel
		const s32 TEMP = state.TEMP[(step.tra + MDEC_CT) & 0x7F];
		s32 B = 0;			//26 bit
		if (!(flags & Step::Zero))
		{
			B = flags & Step::BSel ? ACC : TEMP;
			if (flags & Step::NegB)
				B = -B;
		}

		const s32 X = flags & Step::XSel ? INPUTS : TEMP;	//24 bit

		s32 Y;				//13 bit
		switch (step.ysel)
		{
		case 0:
			Y = FRC_REG;
			break;
		case 1:
			Y = ((s32)(s16)DSPData->COEF[i]) >> 3;	//COEF is 16 bits
			break;
		case 2:
			Y = Y_REG >> 11;
			break;
		default:
			Y = (Y_REG >> 4) & 0x0FFF;
			break;
		}

		if (flags & Step::Yrl)
			Y_REG = INPUTS;

		// Shifter
		// There's a 1-step delay at the output of the X*Y + B adder. So we use the ACC value from the previous step.
		const s32 prevACC = ACC;

		// ACCUM
		ACC = (((s64)X * (s64)Y) >> 12) + B;

		if (!(flags & Step::Output))
			continue;

		s32 SHIFTED = flags & Step::Shifted2x ? (s32)((u32)prevACC << 1) : prevACC;		//24 bit
		if (flags & Step::Saturate)
			SHIFTED = std::min(std::max(SHIFTED, -0x00800000), 0x007FFFFF);

		if (flags & Step::Twt)
			state.TEMP[(step.twa + MDEC_CT) & 0x7F] = SHIFTED;

		if (flags & Step::Frcl)
			FRC_REG = step.shift3 ? SHIFTED & 0x0FFF : SHIFTED >> 11;

		if (flags & (Step::Mrd | Step::Mwt))
		{
			u32 ADDR = DSPData->MADRS[step.masa];
			if (step.adreb)
				ADDR += ADRS_REG & 0x0FFF;
			if (step.nxadr)
				ADDR++;
			if (!step.table)
			{
				ADDR += MDEC_CT;
				ADDR &= state.RBL;		// RBL is ring buffer length - 1
			}
			else
				ADDR &= 0xFFFF;

			ADDR <<= 1;					// Word -> byte address
			ADDR += state.RBP;			// RBP is already a byte address
			u16 *mem = (u16 *)&aica_ram[ADDR & ARAM_MASK];
			if (flags & Step::Mrd)
				MEMVAL[(i + 2) & 3] = UNPACK(*mem);
			if (flags & Step::Mwt)
				// FIXME We should wait for the next step to copy stuff to SRAM (same as read)
				*mem = pack(SHIFTED);
		}

		if (flags & Step::Adrl)
			ADRS_REG = step.shift3 ? SHIFTED >> 12 : INPUTS >> 16;

		if (flags & Step::Ewt)
			DSPData->EFREG[step.ewa] = SHIFTED >> 8;
	}
	--state.MDEC_CT;
	if (state.MDEC_CT == 0)
		state.MDEC_CT = state.RBL + 1;		// RBL is ring buffer length - 1
}

} // namespace aica::dsp
