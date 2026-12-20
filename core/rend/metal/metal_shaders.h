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
constant bool kShadowed      [[function_constant(14)]];	// per-pixel mode: opaque pixel inside a modifier volume
constant int  kMvMode        [[function_constant(15)]];	// per-pixel translucent modifier volume mode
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
	uint polyIndex [[flat]];	// per-pixel mode: translucent polygon number << 17 + vertex index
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
	float shadeScale;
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

static VtxOut transformVertex(VtxIn in, constant VtxUniforms& u)
{
	float4 vpos = u.ndcMat * float4(in.pos, 1.0);
	VtxOut o;
	o.polyIndex = 0;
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

struct QuadOutFS
{
	float4 position [[position]];
};

vertex VtxOut mainVertex(VtxIn in [[stage_in]], constant VtxUniforms& u [[buffer(1)]])
{
	return transformVertex(in, u);
}

vertex VtxOut oitVertex(VtxIn in [[stage_in]], uint vid [[vertex_id]], constant VtxUniforms& u [[buffer(1)]],
		constant int& polyNumber [[buffer(3)]])
{
	VtxOut o = transformVertex(in, u);
	o.polyIndex = uint(polyNumber + int(vid));
	return o;
}

static float depthFromW(float w)
{
	w = 100000.0 * w;
	return log2(1.0 + max(w, -0.999999)) / 34.0;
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

// Polygon shading shared by all passes. May discard.
static float4 shadeColor(VtxOut in, constant FragUniforms& u, constant PolyConsts& pc,
		texture2d<float> tex, texture2d<float> fogTex, texture2d<float> palTex,
		sampler texSampler, sampler fogSampler, sampler palSampler)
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

	if (kShadowed)
		color.rgb *= u.shadeScale;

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
	return color;
}

#define SHADE_ARGS \
		constant FragUniforms& u [[buffer(0)]], \
		constant PolyConsts& pc [[buffer(1)]], \
		texture2d<float> tex [[texture(0)]], \
		texture2d<float> fogTex [[texture(1)]], \
		texture2d<float> palTex [[texture(2)]], \
		sampler texSampler [[sampler(0)]], \
		sampler fogSampler [[sampler(1)]], \
		sampler palSampler [[sampler(2)]]
#define SHADE_CALL(in) shadeColor(in, u, pc, tex, fogTex, palTex, texSampler, fogSampler, palSampler)

fragment FragOut mainFragment(VtxOut in [[stage_in]], SHADE_ARGS)
{
	FragOut out;
	out.color = SHADE_CALL(in);
	out.depth = depthFromW(in.uv.z);
	return out;
}

// ---- per-pixel translucency (same algorithm as the Vulkan OIT renderer) ----
struct OitOpaqueOut
{
	float4 color   [[color(0)]];
	float depth    [[depth(any)]];	// also read by the translucent pass for the manual depth test
};

// Opaque, punch-through and translucent depth passes, opaque colour pass
fragment OitOpaqueOut oitOpaqueFragment(VtxOut in [[stage_in]], SHADE_ARGS)
{
	OitOpaqueOut out;
	out.color = SHADE_CALL(in);
	out.depth = depthFromW(in.uv.z);
	return out;
}

// Depth pass of the polygons without alpha test: only the depth (and the tile clipping), no shading
struct OitDepthOut
{
	float depth [[depth(any)]];
};

fragment OitDepthOut oitDepthFragment(VtxOut in [[stage_in]], constant PolyConsts& pc [[buffer(1)]])
{
	if (kInsideClip) {
		if (in.position.x >= pc.clipTest.x && in.position.x <= pc.clipTest.z
				&& in.position.y >= pc.clipTest.y && in.position.y <= pc.clipTest.w)
			discard_fragment();
	}
	OitDepthOut out;
	out.depth = depthFromW(in.uv.z);
	return out;
}

struct Pixel
{
	uint color;
	float depth;
	uint seq_num;
	uint next;
};

struct OitUniforms
{
	uint pixelBufferSize;	// in pixels
	uint viewportWidth;		// pointer buffer stride
};

#define EOL 0xFFFFFFFFu
#define SHADOW_STENCIL 0x40000000u
#define SHADOW_ACC 0x80000000u

static uint packColors(float4 v)
{
	return (uint(round(v.r * 255.0)) << 24) | (uint(round(v.g * 255.0)) << 16) | (uint(round(v.b * 255.0)) << 8) | uint(round(v.a * 255.0));
}

static float4 unpackColors(uint u)
{
	return float4(float((u >> 24) & 255u), float((u >> 16) & 255u), float((u >> 8) & 255u), float(u & 255u)) / 255.0;
}

static uint getPolyNumber(Pixel p) { return (p.seq_num & 0x3FFFFFFFu) >> 17; }
static uint getPolyIndex(Pixel p) { return p.seq_num & 0x3FFFFFFFu; }

// Translucent polygons: append the shaded fragment to the pixel's linked list
fragment void oitAppendFragment(VtxOut in [[stage_in]], SHADE_ARGS,
		depth2d<float> depthTex [[texture(3)]],	// the opaque depth (this pass has no attachments)
		device Pixel *pixels [[buffer(4)]],
		device atomic_uint *pointers [[buffer(5)]],
		device atomic_uint *counter [[buffer(6)]],
		constant OitUniforms& ou [[buffer(8)]])
{
	const uint2 coords = uint2(in.position.xy);
	const float depth = depthFromW(in.uv.z);
	// Manual depth test against the opaque geometry
	if (depth < depthTex.read(coords))
		discard_fragment();
	const float4 color = SHADE_CALL(in);

	const uint idx = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
	if (idx >= ou.pixelBufferSize)
		// buffer overflow
		discard_fragment();
	Pixel pixel;
	pixel.color = packColors(clamp(color, 0.0, 1.0));
	pixel.depth = depth;
	pixel.seq_num = in.polyIndex;
	pixel.next = atomic_exchange_explicit(&pointers[coords.x + coords.y * ou.viewportWidth], idx, memory_order_relaxed);
	pixels[idx] = pixel;
}

// tsp_isp_pcw / tsp1 packed as in the Vulkan renderer
#define GET_TSP(pp, area1) ((area1) ? (pp).y : (pp).x)
#define getSrcBlendFunc(pp, area1) ((GET_TSP(pp, area1) >> 29) & 7u)
#define getDstBlendFunc(pp, area1) ((GET_TSP(pp, area1) >> 26) & 7u)
#define getSrcSelect(pp, area1) (((GET_TSP(pp, area1) >> 25) & 1u) != 0)
#define getDstSelect(pp, area1) (((GET_TSP(pp, area1) >> 24) & 1u) != 0)
#define getShadowEnable(pp) (((pp).x & 1u) != 0)
#define isTwoVolumes(pp) ((pp).y != 0xFFFFFFFFu)

static float4 blendCoef(uint mode, float4 srcColor, float4 dstColor, bool src)
{
	switch (mode)
	{
	case 0: return float4(0.0);
	case 1: return float4(1.0);
	case 2: return src ? dstColor : srcColor;
	case 3: return float4(1.0) - (src ? dstColor : srcColor);
	case 4: return float4(srcColor.a);
	case 5: return float4(1.0 - srcColor.a);
	case 6: return float4(dstColor.a);
	default: return float4(1.0 - dstColor.a);
	}
}

struct ResolveOut
{
	float4 color [[color(0)]];
};

vertex QuadOutFS fullscreenVertex(uint vid [[vertex_id]])
{
	// one triangle covering the viewport
	QuadOutFS o;
	const float2 p = float2((vid << 1) & 2, vid & 2);
	o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
	return o;
}

// Sort the pixel's fragments and blend them back to front over the opaque colour
fragment ResolveOut oitResolveFragment(QuadOutFS in [[stage_in]], float4 opaque [[color(0)]],
		constant FragUniforms& u [[buffer(0)]],
		device const Pixel *pixels [[buffer(4)]],
		device uint *pointers [[buffer(5)]],
		device const uint2 *trParams [[buffer(7)]],
		constant OitUniforms& ou [[buffer(8)]])
{
	const uint2 coords = uint2(in.position.xy);
	const uint ptrIndex = coords.x + coords.y * ou.viewportWidth;
	uint pixel_list[MAX_PIXELS_PER_FRAGMENT];

	int count = 0;
	uint idx = pointers[ptrIndex];
	if (idx != EOL)
	{
		pixel_list[0] = idx;
		count = 1;
		idx = pixels[idx].next;
		for (; idx != EOL && count < MAX_PIXELS_PER_FRAGMENT; count++)
		{
			const float depth = pixels[idx].depth;
			const uint index = getPolyIndex(pixels[idx]);
			int j = count - 1;
			float jdepth = pixels[pixel_list[j]].depth;
			uint jindex = getPolyIndex(pixels[pixel_list[j]]);
			while (j >= 0 && (jdepth > depth || (jdepth == depth && jindex > index)))
			{
				pixel_list[j + 1] = pixel_list[j];
				j--;
				if (j >= 0)
				{
					jdepth = pixels[pixel_list[j]].depth;
					jindex = getPolyIndex(pixels[pixel_list[j]]);
				}
			}
			pixel_list[j + 1] = idx;
			idx = pixels[idx].next;
		}
	}

	float4 finalColor = opaque;
	float4 secondaryBuffer = float4(0.0);
	for (int i = 0; i < count; i++)
	{
		const Pixel pixel = pixels[pixel_list[i]];
		const uint2 pp = trParams[getPolyNumber(pixel)];
		bool area1 = false;
		bool shadowed = false;
		if ((pixel.seq_num & SHADOW_ACC) == SHADOW_ACC)
		{
			if (isTwoVolumes(pp))
				area1 = true;
			else
				shadowed = true;
		}
		float4 srcColor;
		if (getSrcSelect(pp, area1))
			srcColor = secondaryBuffer;
		else
		{
			srcColor = unpackColors(pixel.color);
			if (shadowed)
				srcColor.rgb *= u.shadeScale;
		}
		const float4 dstColor = getDstSelect(pp, area1) ? secondaryBuffer : finalColor;
		const float4 srcCoef = blendCoef(getSrcBlendFunc(pp, area1), srcColor, dstColor, true);
		const float4 dstCoef = blendCoef(getDstBlendFunc(pp, area1), srcColor, dstColor, false);
		const float4 result = clamp(dstColor * dstCoef + srcColor * srcCoef, 0.0, 1.0);
		if (getDstSelect(pp, area1))
			secondaryBuffer = result;
		else
			finalColor = result;
	}

	if (kDithering)
	{
		float ditherTable[16] = {
			5., 13.,  7., 15.,
			9.,  1., 11.,  3.,
			6., 14.,  4., 12.,
			10., 2.,  8.,  0.
		};
		const float r = ditherTable[int(fmod(in.position.y, 4.0)) * 4 + int(fmod(in.position.x, 4.0))];
		const float4 dv = float4(r, r, r, 1.0) / u.ditherDivisor;
		finalColor = clamp(floor(finalColor * 255.0 + dv) / 255.0, 0.0, 1.0);
	}
	// Reset the list for the next pass
	pointers[ptrIndex] = EOL;
	ResolveOut out;
	out.color = finalColor;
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

static ModVolOut modVolTransform(float3 pos, constant VtxUniforms& u)
{
	float4 vpos = u.ndcMat * float4(pos, 1.0);
	ModVolOut o;
	o.depthW = vpos.z;
	vpos.w = 1.0;
	vpos.z = 0.0;
	vpos.y = -vpos.y;
	o.position = vpos;
	return o;
}

vertex ModVolOut modVolVertex(ModVolIn in [[stage_in]], constant VtxUniforms& u [[buffer(1)]])
{
	return modVolTransform(in.pos, u);
}

fragment ModVolFragOut modVolFragment(ModVolOut in [[stage_in]], constant float& shadowAlpha [[buffer(3)]])
{
	ModVolFragOut out;
	out.color = float4(0.0, 0.0, 0.0, shadowAlpha);
	float w = 100000.0 * in.depthW;
	out.depth = log2(1.0 + max(w, -0.999999)) / 34.0;
	return out;
}

// Per-pixel mode: modifier volumes applied to the translucent fragments (Vulkan OITTranslucentModvolShader)
fragment void oitTrModVolFragment(ModVolOut in [[stage_in]],
		device Pixel *pixels [[buffer(4)]],
		device const uint *pointers [[buffer(5)]],
		device const uint2 *trParams [[buffer(7)]],
		constant OitUniforms& ou [[buffer(8)]])
{
	const float depth = depthFromW(in.depthW);
	const uint2 coords = uint2(in.position.xy);
	uint idx = pointers[coords.x + coords.y * ou.viewportWidth];
	int list_len = 0;
	while (idx != EOL && list_len < MAX_PIXELS_PER_FRAGMENT)
	{
		const Pixel pixel = pixels[idx];
		const uint2 pp = trParams[getPolyNumber(pixel)];
		if (getShadowEnable(pp))
		{
			device atomic_uint *seq = (device atomic_uint *)&pixels[idx].seq_num;
			if (kMvMode == 0) {			// xor
				if (depth >= pixel.depth)
					atomic_fetch_xor_explicit(seq, SHADOW_STENCIL, memory_order_relaxed);
			}
			else if (kMvMode == 1) {	// or
				if (depth >= pixel.depth)
					atomic_fetch_or_explicit(seq, SHADOW_STENCIL, memory_order_relaxed);
			}
			else if (kMvMode == 2) {	// inclusion
				const uint prev = atomic_fetch_and_explicit(seq, ~SHADOW_STENCIL, memory_order_relaxed);
				if ((prev & (SHADOW_STENCIL | SHADOW_ACC)) == SHADOW_STENCIL)
					atomic_store_explicit(seq, pixel.seq_num | SHADOW_ACC, memory_order_relaxed);
			}
			else {						// exclusion
				const uint prev = atomic_fetch_and_explicit(seq, ~(SHADOW_STENCIL | SHADOW_ACC), memory_order_relaxed);
				if ((prev & (SHADOW_STENCIL | SHADOW_ACC)) == SHADOW_ACC)
					atomic_store_explicit(seq, pixel.seq_num | SHADOW_ACC, memory_order_relaxed);
			}
		}
		idx = pixel.next;
		list_len++;
	}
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

// Naomi 2 shaders, compiled with the main source (appended to it). Kept apart so that, should they fail to
// compile, the rest of the renderer still works (Naomi 2 models are then not drawn).
static const char kMetalN2ShaderSource[] = R"MSL(
// ---- Naomi 2 (Elan T&L): the models are transformed and lit here ----
// Same as the Vulkan renderer's N2LightShaderSource / N2VertexShaderSource. Layouts match metal::N2PolyUniforms
// and N2LightModel (hw/pvr/ta_ctx.h).
constant bool kN2LightOn [[function_constant(16)]];	// false for the per-pixel depth pass
constant bool kN2Area1   [[function_constant(17)]];	// second volume of a two-volume polygon

struct N2VtxIn
{
	float3 pos    [[attribute(0)]];
	float4 base   [[attribute(1)]];
	float4 offs   [[attribute(2)]];
	float2 uv     [[attribute(3)]];
	float3 normal [[attribute(4)]];
};

struct N2PolyUniforms
{
	float4x4 mvMat;
	float4x4 normalMat;
	float4x4 projMat;
	int2 envMapping;
	int bumpMapping;
	int pad;
	float2 glossCoef;
	int2 constantColor;
};

struct N2Light
{
	float4 color;
	float4 direction;	// parallel / spot
	float4 position;	// spot / point
	int parallel;
	int routing;
	int dmode;
	int smode;
	int2 diffuse;
	int2 specular;
	float attnDistA;
	float attnDistB;
	float attnAngleA;	// spot
	float attnAngleB;
	int distAttnMode;	// spot / point
	int pad1;
	int pad2;
	int pad3;
};

struct N2LightModel
{
	N2Light lights[16];
	float4 ambientBase[2];
	float4 ambientOffset[2];
	int2 ambientMaterialBase;
	int2 ambientMaterialOffset;
	int lightCount;
	int useBaseOver;
	int bumpId0;
	int bumpId1;
};

#define LMODE_SINGLE_SIDED 0
#define LMODE_DOUBLE_SIDED 1
#define ROUTING_SPEC_TO_OFFSET 1
#define ROUTING_DIFF_TO_OFFSET 2
#define ROUTING_ALPHA 4
#define ROUTING_SUB 8

static void n2ComputeColors(thread float4& baseCol, thread float4& offsetCol, int volIdx, float3 position, float3 normal,
		constant N2PolyUniforms& n2, device const N2LightModel& lm)
{
	if (n2.constantColor[volIdx] == 1)
		return;
	float3 diffuse = float3(0.0);
	float3 specular = float3(0.0);
	float diffuseAlpha = 0.0;
	float specularAlpha = 0.0;
	const float3 reflectDir = reflect(normalize(position), normal);
	const float BASE_FACTOR = 2.0;

	for (int i = 0; i < lm.lightCount && i < 16; i++)
	{
		device const N2Light& light = lm.lights[i];
		float3 lightDir;	// direction to the light
		float3 lightColor = light.color.rgb;
		if (light.parallel == 1)
		{
			lightDir = normalize(light.direction.xyz);
		}
		else
		{
			lightDir = normalize(light.position.xyz - position);
			if (light.attnDistA != 1.0 || light.attnDistB != 0.0)
			{
				float distance = length(light.position.xyz - position);
				if (light.distAttnMode == 0)
					distance = 1.0 / distance;
				lightColor *= clamp(light.attnDistB * distance + light.attnDistA, 0.0, 1.0);
			}
			if (light.attnAngleA != 1.0 || light.attnAngleB != 0.0)
			{
				const float3 spotDir = light.direction.xyz;
				const float cosAngle = 1.0 - max(0.0, dot(lightDir, spotDir));
				lightColor *= clamp(cosAngle * light.attnAngleB + light.attnAngleA, 0.0, 1.0);
			}
		}
		if (light.diffuse[volIdx] == 1)
		{
			float factor = (light.routing & ROUTING_SUB) != 0 ? -BASE_FACTOR : BASE_FACTOR;
			if (light.dmode == LMODE_SINGLE_SIDED)
				factor *= max(dot(normal, lightDir), 0.0);
			else if (light.dmode == LMODE_DOUBLE_SIDED)
				factor *= abs(dot(normal, lightDir));

			if ((light.routing & ROUTING_ALPHA) != 0)
				diffuseAlpha += lightColor.r * factor;
			else if ((light.routing & ROUTING_DIFF_TO_OFFSET) == 0)
				diffuse += lightColor * factor * baseCol.rgb;
			else
				specular += lightColor * factor * baseCol.rgb;
		}
		if (light.specular[volIdx] == 1)
		{
			float factor = (light.routing & ROUTING_SUB) != 0 ? -BASE_FACTOR : BASE_FACTOR;
			if (light.smode == LMODE_SINGLE_SIDED)
				factor *= clamp(pow(max(dot(lightDir, reflectDir), 0.0), n2.glossCoef[volIdx]), 0.0, 1.0);
			else if (light.smode == LMODE_DOUBLE_SIDED)
				factor *= clamp(pow(abs(dot(lightDir, reflectDir)), n2.glossCoef[volIdx]), 0.0, 1.0);

			if ((light.routing & ROUTING_ALPHA) != 0)
				specularAlpha += lightColor.r * factor;
			else if ((light.routing & ROUTING_SPEC_TO_OFFSET) == 0)
				diffuse += lightColor * factor * offsetCol.rgb;
			else
				specular += lightColor * factor * offsetCol.rgb;
		}
	}
	// ambient light
	if (lm.ambientMaterialBase[volIdx] == 1)
		diffuse += lm.ambientBase[volIdx].rgb * baseCol.rgb;
	else
		diffuse += lm.ambientBase[volIdx].rgb;
	if (lm.ambientMaterialOffset[volIdx] == 1)
		specular += lm.ambientOffset[volIdx].rgb * offsetCol.rgb;
	else
		specular += lm.ambientOffset[volIdx].rgb;
	baseCol.rgb = diffuse;
	offsetCol.rgb = specular;

	baseCol.a += diffuseAlpha;
	offsetCol.a += specularAlpha;
	if (lm.useBaseOver == 1)
	{
		const float4 overflow = max(baseCol - float4(1.0), float4(0.0));
		offsetCol += overflow;
	}
	baseCol = clamp(baseCol, 0.0, 1.0);
	offsetCol = clamp(offsetCol, 0.0, 1.0);
}

static VtxOut n2Transform(N2VtxIn in, constant VtxUniforms& u, constant N2PolyUniforms& n2, device const N2LightModel& lm)
{
	float4 vpos = n2.mvMat * float4(in.pos, 1.0);
	VtxIn t;
	t.base = in.base;
	t.offs = in.offs;
	t.uv = in.uv;
	if (kN2LightOn)
	{
		const int vol = kN2Area1 ? 1 : 0;
		const float3x3 normalMat = float3x3(n2.normalMat[0].xyz, n2.normalMat[1].xyz, n2.normalMat[2].xyz);
		const float3 vnorm = normalize(normalMat * in.normal);
		// bump mapping isn't implemented (neither in the Vulkan renderer): no lighting then
		if (n2.bumpMapping == 0)
		{
			n2ComputeColors(t.base, t.offs, vol, vpos.xyz, vnorm, n2, lm);
			if (!kTexture)
				t.base += t.offs;
		}
		// cheap environment mapping
		if (n2.envMapping[vol] == 1)
			t.uv = clamp(t.uv + vnorm.xy / 2.0 + 0.5, 0.0, 1.0);
	}
	vpos = n2.projMat * vpos;
	// perspective divide: the rest is the same as for the Dreamcast's screen-space vertices (z = 1/w)
	t.pos = float3(vpos.xy / vpos.w, 1.0 / vpos.w);
	return transformVertex(t, u);
}

vertex VtxOut n2Vertex(N2VtxIn in [[stage_in]], constant VtxUniforms& u [[buffer(1)]],
		constant N2PolyUniforms& n2 [[buffer(4)]], device const N2LightModel& lm [[buffer(5)]])
{
	return n2Transform(in, u, n2, lm);
}

vertex VtxOut n2OitVertex(N2VtxIn in [[stage_in]], uint vid [[vertex_id]], constant VtxUniforms& u [[buffer(1)]],
		constant int& polyNumber [[buffer(3)]], constant N2PolyUniforms& n2 [[buffer(4)]], device const N2LightModel& lm [[buffer(5)]])
{
	VtxOut o = n2Transform(in, u, n2, lm);
	o.polyIndex = uint(polyNumber + int(vid));
	return o;
}

// Naomi 2 modifier volumes (and the depth-only pass of Naomi 2 translucent polygons): model coordinates
vertex ModVolOut n2ModVolVertex(ModVolIn in [[stage_in]], constant VtxUniforms& u [[buffer(1)]],
		constant N2PolyUniforms& n2 [[buffer(4)]])
{
	float4 vpos = n2.mvMat * float4(in.pos, 1.0);
	vpos.z = min(vpos.z, -0.001);
	vpos = n2.projMat * vpos;
	return modVolTransform(float3(vpos.xy / vpos.w, 1.0 / vpos.w), u);
}

)MSL";


// Per-pixel translucency in tile memory (Apple GPU imageblocks), compiled after the main and Naomi 2 sources.
// Same results as the device memory lists above, but the fragments of each pixel stay in on-chip tile memory
// for the whole frame (a single render pass): no fragment lists in memory, no resolve pass reading them back.
// Structured as Apple's sample "Implementing order-independent transparency with image blocks": one array per
// field in the imageblock, each in raster order group 0, and insertion by swapping the new fragment through
// every layer (no variable count, no shifting). The resolve reads the opaque colour as a plain attachment. The tile memory holds TILE_OIT_LAYERS fragments per pixel; past
// that, the farthest two are merged into one pre-blended layer (see tileMerge), or the farthest is dropped.
// Apple GPUs allow 64 bytes of explicit imageblock per pixel: 4 fragments of 12 bytes and the merged flags.
// Kept apart so that, should they fail to compile, the device memory mode still works.
static const char kMetalTileOitShaderSource[] = R"MSL(
#define TILE_OIT_LAYERS 4
#define TILE_EMPTY_DEPTH (-1.0)		// depth of an empty layer (fragment depths are > -0.59, see depthFromW)

static bool tileEmpty(float depth)
{
	return depth < -0.9;
}

// A fragment, as handled by the shaders (in tile memory, its fields are in separate arrays)
struct TileFragment
{
	uint color;
	float depth;
	uint seq;		// polygon index (as in Pixel::seq_num) and the shadow bits
	// A merged fragment (its bit is set in TileOitBlock::merged) holds instead the affine blend of the
	// fragments it replaces, applied to the colour under it as clamp(dst * D + S):
	// color = S (unorm8 x 4), seq = D (snorm8 x 4). depth is the nearest one's.
};

constant bool kTileMerge [[function_constant(18)]];	// merge the farthest layers when full

// The explicit imageblock: one per pixel. Sorted nearest first (layer 0 is the nearest), empty layers last.
// Every member is in raster order group 0: accesses are done in submission order for each pixel.
struct TileOitBlock
{
	uint colors [[raster_order_group(0)]] [TILE_OIT_LAYERS];
	float depths [[raster_order_group(0)]] [TILE_OIT_LAYERS];	// TILE_EMPTY_DEPTH: empty layer
	uint seqs [[raster_order_group(0)]] [TILE_OIT_LAYERS];
	uint merged [[raster_order_group(0)]];	// bit i: layer i holds merged fragments
};

static TileFragment tileGet(thread const TileOitBlock& block, ushort i)
{
	TileFragment f;
	f.color = block.colors[i];
	f.depth = block.depths[i];
	f.seq = block.seqs[i];
	return f;
}

static bool tileIsMerged(thread const TileOitBlock& block, ushort i)
{
	return ((block.merged >> i) & 1u) != 0;
}

// Whether a is in front of b: larger depth (nearer), then the later polygon. A merged layer replaced
// farther fragments and has no polygon index: on equal depths it's behind.
static bool tileNearer(TileFragment a, bool aMerged, TileFragment b, bool bMerged)
{
	if (a.depth != b.depth)
		return a.depth > b.depth;
	if (aMerged || bMerged)
		return bMerged && !aMerged;
	return (a.seq & 0x3FFFFFFFu) > (b.seq & 0x3FFFFFFFu);
}

// The blend of a fragment as an affine function of the colour under it: result = dst * D + S
// (exact for every Dreamcast blend mode except those using the destination alpha, before clamping).
// false if it can't be expressed so (secondary accumulation buffer).
static bool tileAffine(TileFragment f, bool merged, device const uint2 *trParams, thread float4& D, thread float4& S)
{
	if (merged)
	{
		D = unpack_snorm4x8_to_float(f.seq);
		S = unpack_unorm4x8_to_float(f.color);
		return true;
	}
	const uint2 pp = trParams[(f.seq & 0x3FFFFFFFu) >> 17];
	if (getSrcSelect(pp, false) || getDstSelect(pp, false))
		return false;
	const float4 src = unpackColors(f.color);
	const uint srcFunc = getSrcBlendFunc(pp, false);
	const uint dstFunc = getDstBlendFunc(pp, false);
	const float4 zero = float4(0.0);
	const float4 one = float4(1.0);
	S = src * blendCoef(srcFunc, src, zero, true);
	const float4 r1 = one * blendCoef(dstFunc, src, one, false) + src * blendCoef(srcFunc, src, one, true);
	D = r1 - S;
	return true;
}

// Merges back (blended first) and front into one fragment. false if one of them can't be merged.
static bool tileMerge(TileFragment back, bool backMerged, TileFragment front, bool frontMerged,
		device const uint2 *trParams, thread TileFragment& out)
{
	float4 D1, S1, D2, S2;
	if (!tileAffine(back, backMerged, trParams, D1, S1) || !tileAffine(front, frontMerged, trParams, D2, S2))
		return false;
	// front(back(dst)) = (dst * D1 + S1) * D2 + S2
	const float4 D = clamp(D1 * D2, -1.0, 1.0);
	const float4 S = clamp(S1 * D2 + S2, 0.0, 1.0);
	out.color = pack_float_to_unorm4x8(S);
	out.seq = pack_float_to_snorm4x8(D);
	out.depth = front.depth;
	return true;
}

// Inserts a fragment by carrying it through every layer, swapping it with each layer it's in front of
// (as Apple's sample does): what comes out at the end is the farthest of the pixel's fragments, or an empty
// layer. Returns 0, or 1 if the pixel was full and the farthest two layers were merged, or 2 if the farthest
// fragment had to be dropped.
static uint tileInsert(thread TileOitBlock& block, TileFragment f, device const uint2 *trParams)
{
	bool fMerged = false;
	uint merged = block.merged;
	for (ushort i = 0; i < TILE_OIT_LAYERS; i++)
	{
		const TileFragment layer = tileGet(block, i);
		const bool layerMerged = ((merged >> i) & 1u) != 0;
		const bool insert = tileNearer(f, fMerged, layer, layerMerged);
		block.colors[i] = insert ? f.color : layer.color;
		block.depths[i] = insert ? f.depth : layer.depth;
		block.seqs[i] = insert ? f.seq : layer.seq;
		const bool keptMerged = insert ? fMerged : layerMerged;
		merged = (merged & ~(1u << i)) | (keptMerged ? (1u << i) : 0u);
		f.color = insert ? layer.color : f.color;
		f.depth = insert ? layer.depth : f.depth;
		f.seq = insert ? layer.seq : f.seq;
		fMerged = insert ? layerMerged : fMerged;
	}
	uint result = 0;
	if (!tileEmpty(f.depth))
	{
		// The pixel was full: f is the farthest fragment. Merge it into the farthest layer, or drop it.
		result = 2;
		const ushort last = TILE_OIT_LAYERS - 1;
		TileFragment combined;
		if (kTileMerge && tileMerge(f, fMerged, tileGet(block, last), ((merged >> last) & 1u) != 0, trParams, combined))
		{
			block.colors[last] = combined.color;
			block.depths[last] = combined.depth;
			block.seqs[last] = combined.seq;
			merged |= 1u << last;
			result = 1;
		}
	}
	block.merged = merged;
	return result;
}

// Whether a fragment leaves the pixel unchanged when blended (such as the transparent texels of a sprite or
// text quad): it doesn't need a layer. Conservative: not for the secondary buffer, two-volume polygons or
// the destination alpha blend modes.
static bool tileNoEffect(uint color, uint2 pp, float shadeScale)
{
	if (isTwoVolumes(pp) || getSrcSelect(pp, false) || getDstSelect(pp, false))
		return false;
	const uint srcFunc = getSrcBlendFunc(pp, false);
	const uint dstFunc = getDstBlendFunc(pp, false);
	if (srcFunc >= 6 || dstFunc >= 6)
		return false;
	const float4 zero = float4(0.0);
	const float4 one = float4(1.0);
	const float eps = 0.5 / 255.0;
	float4 src = unpackColors(color);
	for (int pass = 0; pass < 2; pass++)
	{
		if (pass == 1)
		{
			// a modifier volume may darken it later
			if (!getShadowEnable(pp))
				break;
			src.rgb *= shadeScale;
		}
		// the blend as dst * D + S (affine for these modes)
		const float4 S = src * blendCoef(srcFunc, src, zero, true);
		const float4 D = blendCoef(dstFunc, src, one, false) + src * blendCoef(srcFunc, src, one, true) - S;
		if (any(abs(S) > eps) || any(abs(D - 1.0) > eps))
			return false;
	}
	return true;
}

// Start of each render pass: no fragments. Writes the whole block (no partial view of it: a view of only
// some of its arrays didn't reach the tile memory, leaving zeros that looked like 4 black layers).
struct TileClearOut
{
	TileOitBlock block [[imageblock_data]];
};

fragment TileClearOut oitTileClearFragment(QuadOutFS in [[stage_in]])
{
	TileClearOut out;
	for (ushort i = 0; i < TILE_OIT_LAYERS; i++)
	{
		out.block.colors[i] = 0;
		out.block.depths[i] = TILE_EMPTY_DEPTH;
		out.block.seqs[i] = 0;
	}
	out.block.merged = 0;
	return out;
}

// Translucent polygons: the hardware depth test (greater or equal, no write) rejects the hidden fragments
struct TileAppendOut
{
	TileOitBlock block [[imageblock_data]];
	float depth [[depth(any)]];
};

fragment TileAppendOut oitTileAppendFragment(VtxOut in [[stage_in]], SHADE_ARGS, TileOitBlock block [[imageblock_data]],
		device const uint2 *trParams [[buffer(7)]],
		device atomic_uint *tileStats [[buffer(6)]])	// [0] merged, [1] dropped layers
{
	const float depth = depthFromW(in.uv.z);
	const float4 color = SHADE_CALL(in);
	TileFragment f;
	f.color = packColors(clamp(color, 0.0, 1.0));
	f.depth = depth;
	f.seq = in.polyIndex;
	// Only 4 layers fit: don't spend one on a fragment that changes nothing
	if (!tileNoEffect(f.color, trParams[(f.seq & 0x3FFFFFFFu) >> 17], u.shadeScale))
	{
		const uint result = tileInsert(block, f, trParams);
		if (result != 0)
			atomic_fetch_add_explicit(&tileStats[result - 1], 1u, memory_order_relaxed);
	}
	else
		discard_fragment();	// the block is left as it is
	TileAppendOut out;
	out.block = block;
	out.depth = depth;
	return out;
}

// Translucent modifier volumes: update the shadow bits of the pixel's fragments
struct TileBlockOut
{
	TileOitBlock block [[imageblock_data]];
};

fragment TileBlockOut oitTileTrModVolFragment(ModVolOut in [[stage_in]], TileOitBlock block [[imageblock_data]],
		device const uint2 *trParams [[buffer(7)]])
{
	const float depth = depthFromW(in.depthW);
	for (ushort i = 0; i < TILE_OIT_LAYERS; i++)
	{
		const TileFragment f = tileGet(block, i);
		if (tileEmpty(f.depth) || tileIsMerged(block, i))
			continue;		// empty, or already blended: no shadow
		const uint2 pp = trParams[(f.seq & 0x3FFFFFFFu) >> 17];
		if (!getShadowEnable(pp))
			continue;
		uint s = f.seq;
		if (kMvMode == 0) {			// xor
			if (depth >= f.depth)
				s ^= SHADOW_STENCIL;
		}
		else if (kMvMode == 1) {	// or
			if (depth >= f.depth)
				s |= SHADOW_STENCIL;
		}
		else if (kMvMode == 2) {	// inclusion
			const uint prev = s;
			s &= ~SHADOW_STENCIL;
			if ((prev & (SHADOW_STENCIL | SHADOW_ACC)) == SHADOW_STENCIL)
				s = prev | SHADOW_ACC;
		}
		else {						// exclusion
			const uint prev = s;
			s &= ~(SHADOW_STENCIL | SHADOW_ACC);
			if ((prev & (SHADOW_STENCIL | SHADOW_ACC)) == SHADOW_ACC)
				s = prev | SHADOW_ACC;
		}
		block.seqs[i] = s;
	}
	TileBlockOut out;
	out.block = block;
	return out;
}

// Blend the pixel's fragments back to front over the opaque colour. Only reads the tile memory, as in
// Apple's sample: the next render pass starts with oitTileClearFragment.
// The opaque colour is a plain colour attachment read: unlike Apple's sample, it's not put in raster order
// group 0, which made it read black (the opaque polygons write it through the regular colour output, outside
// that group).
struct TileResolveOut
{
	float4 color [[color(0)]];
};

fragment TileResolveOut oitTileResolveFragment(QuadOutFS in [[stage_in]], float4 opaque [[color(0)]],
		TileOitBlock block [[imageblock_data]],
		constant FragUniforms& u [[buffer(0)]],
		device const uint2 *trParams [[buffer(7)]])
{
	float4 finalColor = opaque;
	float4 secondaryBuffer = float4(0.0);
	for (short i = TILE_OIT_LAYERS - 1; i >= 0; i--)	// farthest first
	{
		const TileFragment f = tileGet(block, (ushort)i);
		if (tileEmpty(f.depth))
			continue;
		if (tileIsMerged(block, (ushort)i))
		{
			const float4 D = unpack_snorm4x8_to_float(f.seq);
			const float4 S = unpack_unorm4x8_to_float(f.color);
			finalColor = clamp(finalColor * D + S, 0.0, 1.0);
			continue;
		}
		const uint2 pp = trParams[(f.seq & 0x3FFFFFFFu) >> 17];
		bool area1 = false;
		bool shadowed = false;
		if ((f.seq & SHADOW_ACC) == SHADOW_ACC)
		{
			if (isTwoVolumes(pp))
				area1 = true;
			else
				shadowed = true;
		}
		float4 srcColor;
		if (getSrcSelect(pp, area1))
			srcColor = secondaryBuffer;
		else
		{
			srcColor = unpackColors(f.color);
			if (shadowed)
				srcColor.rgb *= u.shadeScale;
		}
		const float4 dstColor = getDstSelect(pp, area1) ? secondaryBuffer : finalColor;
		const float4 srcCoef = blendCoef(getSrcBlendFunc(pp, area1), srcColor, dstColor, true);
		const float4 dstCoef = blendCoef(getDstBlendFunc(pp, area1), srcColor, dstColor, false);
		const float4 result = clamp(dstColor * dstCoef + srcColor * srcCoef, 0.0, 1.0);
		if (getDstSelect(pp, area1))
			secondaryBuffer = result;
		else
			finalColor = result;
	}
	if (kDithering)
	{
		float ditherTable[16] = {
			5., 13.,  7., 15.,
			9.,  1., 11.,  3.,
			6., 14.,  4., 12.,
			10., 2.,  8.,  0.
		};
		const float r = ditherTable[int(fmod(in.position.y, 4.0)) * 4 + int(fmod(in.position.x, 4.0))];
		const float4 dv = float4(r, r, r, 1.0) / u.ditherDivisor;
		finalColor = clamp(floor(finalColor * 255.0 + dv) / 255.0, 0.0, 1.0);
	}
	TileResolveOut out;
	out.color = finalColor;
	return out;
}
)MSL";
