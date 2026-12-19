/*
	Hand-written MSL for the native Metal renderer. No GLSL, SPIR-V or SPIRV-Cross is involved:
	the preprocessor permutations of the Vulkan renderer's GLSL are Metal function constants here
	(see DrawState in metal_rhi.h), specialized at pipeline creation time.
	GPL-2.0-or-later, see metal_context.h

	Coordinate conventions: the Dreamcast projection matrices produce Vulkan-style NDC (y down),
	so the vertex shaders flip y. Depth is written by the fragment shader, as in the Vulkan renderer.
*/
#pragma once

static const char kMetalShaderSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

// ---- function constants (indices must match metal_rhi.mm) ----
constant bool kGouraud        [[function_constant(0)]];
constant bool kAlphaTest      [[function_constant(1)]];
constant bool kInsideClip     [[function_constant(2)]];
constant bool kUseAlpha       [[function_constant(3)]];
constant bool kTexture        [[function_constant(4)]];
constant bool kIgnoreTexAlpha [[function_constant(5)]];
constant bool kOffset         [[function_constant(6)]];
constant bool kBumpMap        [[function_constant(7)]];
constant bool kClamping       [[function_constant(8)]];
constant bool kTrilinear      [[function_constant(9)]];
constant bool kDithering      [[function_constant(10)]];
constant int  kShadInstr      [[function_constant(11)]];
constant int  kFogCtrl        [[function_constant(12)]];
constant int  kPalette        [[function_constant(13)]];
constant bool kRotate         [[function_constant(20)]];
constant bool kQuadIgnoreAlpha [[function_constant(21)]];

#define PI 3.1415926

// ---- main polygon shaders ----
struct VtxIn
{
	float3 pos  [[attribute(0)]];
	float4 base [[attribute(1)]];
	float4 offs [[attribute(2)]];
	float2 uv   [[attribute(3)]];
};

struct VtxOut
{
	float4 position [[position]];
	float4 baseFlat [[flat]];
	float4 offsFlat [[flat]];
	float4 baseSmooth;
	float4 offsSmooth;
	float3 uv;
};

struct VtxUniforms
{
	float4x4 ndcMat;
};

struct FragUniforms
{
	float4 colorClampMin;
	float4 colorClampMax;
	float4 fogColRam;
	float4 fogColVert;
	float4 ditherDivisor;
	float alphaTestValue;
	float fogDensity;
};

struct FragOut
{
	float4 color [[color(0)]];
	float depth  [[depth(any)]];
};

struct PolyConsts
{
	float4 clipTest;
	float trilinearAlpha;
	float paletteIndex;
};

vertex VtxOut mainVertex(VtxIn in [[stage_in]], constant VtxUniforms& u [[buffer(1)]])
{
	float4 vpos = u.ndcMat * float4(in.pos, 1.0);
	VtxOut o;
	o.baseFlat = in.base;
	o.offsFlat = in.offs;
	o.baseSmooth = in.base;
	o.offsSmooth = in.offs;
	o.uv = float3(in.uv, vpos.z);
	if (kGouraud) {
		o.baseSmooth *= vpos.z;
		o.offsSmooth *= vpos.z;
	}
	o.uv.xy *= vpos.z;
	// Depth is written per pixel by the fragment shader, as in the Vulkan renderer: the Dreamcast depth
	// mapping isn't linear in screen space, so interpolating it per vertex gives wrong results.
	vpos.w = 1.0;
	vpos.z = 0.0;
	vpos.y = -vpos.y;
	o.position = vpos;
	return o;
}

float fogMode2(float w, float density, texture2d<float> fogTex, sampler fogSampler)
{
	float z = clamp(density * w, 1.0, 255.9999);
	float e = floor(log2(z));
	float m = z * 16.0 / pow(2.0, e) - 16.0;
	float idx = floor(m) + e * 16.0 + 0.5;
	return fogTex.sample(fogSampler, float2(idx / 128.0, 0.75 - (m - floor(m)) / 2.0)).r;
}

float4 getPaletteEntry(float colIdx, float paletteIndex, texture2d<float> palTex, sampler palSampler)
{
	return palTex.sample(palSampler, float2(colIdx * 255.0 / 1023.0 + paletteIndex, 0.5));
}

float4 palettePixelBilinear(float2 coords, float paletteIndex, texture2d<float> tex, sampler texSampler,
		texture2d<float> palTex, sampler palSampler)
{
	float2 texSize = float2(tex.get_width(), tex.get_height());
	float2 pixCoord = coords * texSize - 0.5;
	float2 originPixCoord = floor(pixCoord);
	float2 sampleUV = (originPixCoord + 0.5) / texSize;

	float4 c00 = getPaletteEntry(tex.sample(texSampler, sampleUV).r, paletteIndex, palTex, palSampler);
	float4 c01 = getPaletteEntry(tex.sample(texSampler, sampleUV, int2(0, 1)).r, paletteIndex, palTex, palSampler);
	float4 c11 = getPaletteEntry(tex.sample(texSampler, sampleUV, int2(1, 1)).r, paletteIndex, palTex, palSampler);
	float4 c10 = getPaletteEntry(tex.sample(texSampler, sampleUV, int2(1, 0)).r, paletteIndex, palTex, palSampler);

	float2 weight = pixCoord - originPixCoord;
	float4 temp0 = mix(c00, c10, weight.x);
	float4 temp1 = mix(c01, c11, weight.x);
	return mix(temp0, temp1, weight.y);
}

fragment FragOut mainFragment(VtxOut in [[stage_in]],
		constant FragUniforms& u [[buffer(0)]],
		constant PolyConsts& pc [[buffer(1)]],
		texture2d<float> tex [[texture(0)]],
		texture2d<float> fogTex [[texture(1)]],
		texture2d<float> palTex [[texture(2)]],
		sampler texSampler [[sampler(0)]],
		sampler fogSampler [[sampler(1)]],
		sampler palSampler [[sampler(2)]])
{
	// Clip inside the box
	if (kInsideClip) {
		if (in.position.x >= pc.clipTest.x && in.position.x <= pc.clipTest.z
				&& in.position.y >= pc.clipTest.y && in.position.y <= pc.clipTest.w)
			discard_fragment();
	}

	float4 color = in.baseFlat;
	float4 offset = in.offsFlat;
	if (kGouraud) {
		color = in.baseSmooth / in.uv.z;
		offset = in.offsSmooth / in.uv.z;
	}
	if (!kUseAlpha)
		color.a = 1.0;
	if (kFogCtrl == 3)
		color = float4(u.fogColRam.rgb, fogMode2(in.uv.z, u.fogDensity, fogTex, fogSampler));

	if (kTexture) {
		float2 uv = in.uv.xy / in.uv.z;
		float4 texcol;
		if (kPalette == 0)
			texcol = tex.sample(texSampler, uv);
		else if (kPalette == 1)
			texcol = getPaletteEntry(tex.sample(texSampler, uv).r, pc.paletteIndex, palTex, palSampler);
		else
			texcol = palettePixelBilinear(uv, pc.paletteIndex, tex, texSampler, palTex, palSampler);

		if (kBumpMap) {
			float s = PI / 2.0 * (texcol.a * 15.0 * 16.0 + texcol.r * 15.0) / 255.0;
			float r = 2.0 * PI * (texcol.g * 15.0 * 16.0 + texcol.b * 15.0) / 255.0;
			texcol.a = clamp(offset.a + offset.r * sin(s) + offset.g * cos(s) * cos(r - 2.0 * PI * offset.b), 0.0, 1.0);
			texcol.rgb = float3(1.0, 1.0, 1.0);
		}
		else if (kIgnoreTexAlpha) {
			texcol.a = 1.0;
		}
		if (kShadInstr == 0) {
			color = texcol;
		}
		else if (kShadInstr == 1) {
			color.rgb *= texcol.rgb;
			color.a = texcol.a;
		}
		else if (kShadInstr == 2) {
			color.rgb = mix(color.rgb, texcol.rgb, texcol.a);
		}
		else {
			color *= texcol;
		}
		if (kOffset && !kBumpMap)
			color.rgb += offset.rgb;
	}

	if (kClamping)
		color = clamp(color, u.colorClampMin, u.colorClampMax);

	if (kFogCtrl == 0)
		color.rgb = mix(color.rgb, u.fogColRam.rgb, fogMode2(in.uv.z, u.fogDensity, fogTex, fogSampler));
	if (kFogCtrl == 1 && kOffset && !kBumpMap)
		color.rgb = mix(color.rgb, u.fogColVert.rgb, offset.a);

	if (kTrilinear)
		color *= pc.trilinearAlpha;

	if (kAlphaTest) {
		color.a = round(color.a * 255.0) / 255.0;
		if (u.alphaTestValue > color.a)
			discard_fragment();
		color.a = 1.0;
	}

	if (kDithering) {
		float ditherTable[16] = {
			5., 13.,  7., 15.,
			9.,  1., 11.,  3.,
			6., 14.,  4., 12.,
			10., 2.,  8.,  0.
		};
		int ix = int(fmod(in.position.x, 4.0));
		int iy = int(fmod(in.position.y, 4.0));
		float r = ditherTable[iy * 4 + ix];
		float4 dv = float4(r, r, r, 1.0) / u.ditherDivisor;
		color = clamp(floor(color * 255.0 + dv) / 255.0, 0.0, 1.0);
	}
	FragOut out;
	out.color = color;
	float w = 100000.0 * in.uv.z;
	out.depth = log2(1.0 + max(w, -0.999999)) / 34.0;
	return out;
}

// ---- modifier volumes ----
struct ModVolIn
{
	float3 pos [[attribute(0)]];
};

struct ModVolOut
{
	float4 position [[position]];
	float depthW;
};

struct ModVolFragOut
{
	float4 color [[color(0)]];
	float depth  [[depth(any)]];
};

vertex ModVolOut modVolVertex(ModVolIn in [[stage_in]], constant VtxUniforms& u [[buffer(1)]])
{
	float4 vpos = u.ndcMat * float4(in.pos, 1.0);
	ModVolOut o;
	o.depthW = vpos.z;
	vpos.w = 1.0;
	vpos.z = 0.0;
	vpos.y = -vpos.y;
	o.position = vpos;
	return o;
}

fragment ModVolFragOut modVolFragment(ModVolOut in [[stage_in]], constant float& shadowAlpha [[buffer(3)]])
{
	ModVolFragOut out;
	out.color = float4(0.0, 0.0, 0.0, shadowAlpha);
	float w = 100000.0 * in.depthW;
	out.depth = log2(1.0 + max(w, -0.999999)) / 34.0;
	return out;
}

// ---- screen quad ----
struct QuadOut
{
	float4 position [[position]];
	float2 uv;
};

vertex QuadOut quadVertex(uint vid [[vertex_id]], constant float *v [[buffer(0)]])
{
	float x = v[vid * 5 + 0];
	float y = v[vid * 5 + 1];
	float z = v[vid * 5 + 2];
	float2 p = kRotate ? float2(y, -x) : float2(x, y);
	QuadOut o;
	o.position = float4(p.x, -p.y, z, 1.0);	// Vulkan style (y down) -> Metal
	o.uv = float2(v[vid * 5 + 3], v[vid * 5 + 4]);
	return o;
}

fragment float4 quadFragment(QuadOut in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]])
{
	float4 c = tex.sample(s, in.uv);
	if (kQuadIgnoreAlpha)
		c.a = 1.0;
	return c;
}
)MSL";
