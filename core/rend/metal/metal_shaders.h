/*
	Hand written Metal Shading Language sources. No GLSL, SPIR-V or SPIRV-Cross involved.
	GPL-2.0-or-later, see metal_context.h

	Variants are selected with Metal function constants (the equivalent of the GLSL #define
	permutations the Vulkan renderer compiles at runtime): see MetalShaders in metal_renderer.mm
*/
#pragma once

// Full screen / framebuffer quad
static const char kQuadShaderSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant bool ignoreTexAlpha [[function_constant(0)]];

struct QuadVertexIn {
	float3 pos [[attribute(0)]];
	float2 uv  [[attribute(1)]];
};

struct QuadVaryings {
	float4 position [[position]];
	float2 uv;
};

vertex QuadVaryings quadVertex(QuadVertexIn in [[stage_in]])
{
	QuadVaryings out;
	out.position = float4(in.pos, 1.0);
	out.uv = in.uv;
	return out;
}

fragment float4 quadFragment(QuadVaryings in [[stage_in]],
							 texture2d<float> tex [[texture(0)]],
							 sampler smp [[sampler(0)]])
{
	float4 color = tex.sample(smp, in.uv);
	if (ignoreTexAlpha)
		color.a = 1.0;
	return color;
}
)MSL";
