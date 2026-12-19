/*
	Plain C++ interface to the Objective-C++ Metal code (the "RHI").

	Objective-C++ files get UIKit through the iOS prefix header, whose MacTypes.h defines a global
	'struct Rect' that conflicts with Flycast's (hw/pvr/ta_ctx.h). Everything that needs ta_ctx.h or
	Renderer_if.h therefore lives in .cpp files and talks to the Metal code through this header,
	using opaque handles. GPL-2.0-or-later, see metal_context.h
*/
#pragma once
#include <cstddef>
#include <cstdint>

namespace metal
{
typedef void *Handle;	// retained Metal object (MTLTexture), null if invalid

// sizeof(Vertex) in hw/pvr/ta_ctx.h, checked by a static_assert in metal_renderer.cpp
constexpr int kVertexStride = 56;

enum class TexFormat { RGBA8, R8 };

// Layouts match the MSL structs in metal_shaders.h
struct VertexUniforms
{
	float ndcMat[16];	// column-major
};

struct FragmentUniforms
{
	float colorClampMin[4];
	float colorClampMax[4];
	float fogColRam[4];
	float fogColVert[4];
	float ditherDivisor[4];
	float alphaTestValue;
	float fogDensity;
	float pad[2];
};

struct PolyConstants
{
	float clipTest[4];		// x0, y0, x1, y1 in pixels
	float trilinearAlpha;
	float paletteIndex;
	float pad[2];
};

// Everything that selects a pipeline / depth-stencil / raster state for one polygon
struct DrawState
{
	// fragment shader variant (function constants)
	bool gouraud = false;
	bool alphaTest = false;
	bool insideClip = false;
	bool useAlpha = false;
	bool texture = false;
	bool ignoreTexAlpha = false;
	bool offset = false;
	bool bumpmap = false;
	bool clamping = false;
	bool trilinear = false;
	bool dithering = false;
	int shaderInstr = 0;	// 0 - 3
	int fog = 2;			// 0 - 3, 2 = none
	int palette = 0;		// 0 - 2
	// blend (Dreamcast instruction codes 0 - 7)
	int srcBlend = 1;
	int dstBlend = 0;
	// raster
	int cullMode = 0;		// DC CullMode: 2 = front, 3 = back, other = none
	// depth / stencil
	int depthFunc = 7;		// DC depth mode 0 - 7 (never, less, equal, lequal, greater, nequal, gequal, always)
	bool depthWrite = true;
	int stencilMode = 0;	// 0 = off, 1 = write 0, 2 = write 0x80
	// topology
	bool triangleList = false;	// otherwise triangle strip with primitive restart
};

struct SamplerDesc
{
	bool linear = false;
	bool mipLinear = false;
	bool clampU = false;
	bool clampV = false;
	bool flipU = false;
	bool flipV = false;
	int anisotropy = 1;	// 1 = off
};

bool init();
void term();
// CPU time spent in Renderer::Process, for the periodic performance log
void noteProcessTime(double milliseconds);
// CPU time spent in Renderer::Present
void notePresentTime(double milliseconds);

// Textures. Every upload creates a new texture (the old one stays alive as long as in-flight command buffers use it).
Handle createTexture(int width, int height, int mipLevels, TexFormat format);
void uploadTextureLevel(Handle texture, int level, int width, int height, const void *data, size_t bytesPerRow);
void generateMipmaps(Handle texture);
void releaseHandle(Handle handle);

// Game render target + pass. Colour is RGBA8, depth/stencil is Depth32Float_Stencil8.
bool beginGameFrame(int width, int height, bool clear);
void endGameFrame();
bool gameFrameActive();

// Render to texture: a colour texture that can be rendered to and sampled (RGBA8)
Handle createRenderTexture(int width, int height);
bool beginTextureFrame(Handle target, int width, int height);	// always clears; end with endGameFrame()
// Copies the top-left width x height pixels of a render texture (or of the game render target if null)
// to CPU memory (RGBA8, tightly packed). Waits for the GPU.
bool readRenderTexture(Handle texture, int width, int height, void *dst);
bool hasGameTarget();

void uploadGeometry(const void *vertices, size_t vertexBytes, const void *indices, size_t indexBytes);
void setFrameUniforms(const VertexUniforms& vertex, const FragmentUniforms& fragment, Handle fogTexture, Handle paletteTexture);
void setScissor(int x, int y, int width, int height);
void setPolyConstants(const PolyConstants& constants);
void setState(const DrawState& state);
void bindTexture(Handle texture, const SamplerDesc& sampler);
void drawIndexed(uint32_t firstIndex, uint32_t indexCount);

// Modifier volumes. The triangles (ModTriangle, 3 x float3 per triangle) are uploaded once per frame.
enum class ModVolMode { Xor, Or, Inclusion, Exclusion };
void uploadModVolGeometry(const void *triangles, size_t bytes);
void drawModVol(ModVolMode mode, int cullMode, uint32_t firstTriangle, uint32_t triangleCount);
// Writes the depth of translucent triangles (no colour), for multi-pass frames (Cosmic Smash)
void drawDepthPass(int cullMode, uint32_t firstIndex, uint32_t indexCount);
// Darkens the pixels left inside the volumes: draws indices [0, 4) of the main geometry (the background quad)
void drawModVolFinal(float shadowAlpha);

// Called by the ImGui driver when the menu is open, to draw the last emulated frame behind it
void setLastFrameCallback(void (*callback)());
void drawLastFrame();

// Start (or continue) the drawable's render pass, clearing it to black. false if no drawable is available.
bool beginScreenPass();

// Draw a texture (or the game target if null) as a quad into the drawable, followed by whatever the
// ImGui driver draws in the same pass. quad = 4 vertices x (x, y, z, u, v) in Vulkan-style NDC (y down).
bool presentTexture(Handle texture, int viewX, int viewY, int viewWidth, int viewHeight,
		const float *quad, bool rotate, bool nearest, bool ignoreAlpha);
}
