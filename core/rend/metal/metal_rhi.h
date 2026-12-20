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

struct ImDrawData;

namespace metal
{
typedef void *Handle;	// retained Metal object (MTLTexture), null if invalid

// sizeof(Vertex) in hw/pvr/ta_ctx.h, checked by a static_assert in metal_renderer.cpp
constexpr int kVertexStride = 56;
// sizeof(N2LightModel) in hw/pvr/ta_ctx.h, also checked there
constexpr size_t kN2LightModelSize = 1888;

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
	float shadeScale;		// per-pixel mode: colour scale of shadowed pixels
	float pad;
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
	int stencilMode = 0;	// 0 = off, 1 = write 0, 2 = write 0x80, 3 = test == 0x81, 4 = test != 0x81
	// topology
	bool triangleList = false;	// otherwise triangle strip with primitive restart
	// per-pixel (OIT) mode
	int oitPass = -1;		// -1 = normal renderer, 0 = depth/stencil, 1 = colour, 2 = translucent append
	bool shadowed = false;	// opaque pixel inside a modifier volume: darken
	bool area1 = false;		// two-volume polygon: use the second set of vertex colours and uv
	// Naomi 2: model-space vertices, transformed and lit by the vertex shader (set setN2Polygon first)
	bool naomi2 = false;
	// per-pixel append pass in tile memory (set by the RHI)
	bool tileOit = false;
	bool tileMerge = false;	// tile memory: merge the farthest layers when full (otherwise drop)
};

// Naomi 2 polygon or modifier volume: Elan transform and lighting parameters. Layout matches the MSL struct.
struct N2PolyUniforms
{
	float mvMat[16];		// column-major, as in rend_context::matrices
	float normalMat[16];
	float projMat[16];
	int envMapping[2];
	int bumpMapping;
	int pad;
	float glossCoef[2];
	int constantColor[2];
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

// perPixelLayers / pixelBufferBytes: per-pixel mode settings (maximum layers per pixel, fragment buffer size)
bool init(int perPixelLayers, int64_t pixelBufferBytes);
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
// Same copy without waiting: beginReadback queues it on the GPU and returns at once, finishReadback
// (later, when the pixels are needed) waits for it if it isn't done yet, copies the pixels and frees it.
typedef void *Readback;
Readback beginReadback(Handle texture, int width, int height);
bool finishReadback(Readback readback, void *dst);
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
// naomi2: model-space volume, transformed with the matrices of the last setN2Polygon
void drawModVol(ModVolMode mode, int cullMode, uint32_t firstTriangle, uint32_t triangleCount, bool naomi2 = false);
// Writes the depth of translucent triangles (no colour), for multi-pass frames (Cosmic Smash)
void drawDepthPass(int cullMode, uint32_t firstIndex, uint32_t indexCount, bool naomi2 = false);

// ---- Naomi 2 ----
// false if the Naomi 2 shaders couldn't be built (Naomi 2 models can't be drawn then)
bool naomi2Supported();
// The frame's light models (array of N2LightModel, hw/pvr/ta_ctx.h), after uploadGeometry
void uploadN2LightModels(const void *models, size_t bytes);
// Matrices and lighting parameters for the next Naomi 2 draws. lightModel: index in the uploaded models.
void setN2Polygon(const N2PolyUniforms& uniforms, int lightModel);
// Darkens the pixels left inside the volumes: draws indices [0, 4) of the main geometry (the background quad)
void drawModVolFinal(float shadowAlpha);

// ---- Per-pixel translucency (same algorithm as the Vulkan OIT renderer) ----
// Frame flow, for each Dreamcast render pass: geometry pass (depth + stencil prepass of opaque/punch-through,
// opaque modifier volumes, colour pass) -> append pass (translucent fragments into per-pixel lists,
// translucent modifier volumes) -> resolve (sort and blend) -> [depth-only translucent pass if not the last].
// Starts the frame and the first geometry pass. rttTarget: render to this texture, else to the game target.
// tileMemory: keep the translucent fragments in tile memory (one render pass for the frame), if the device allows it
bool oitBeginFrame(Handle rttTarget, int width, int height, bool clearColor, bool tileMemory);
// Geometry pass of the following render passes, and the translucent depth-only pass (everything is loaded)
void oitBeginGeometryPass();
// Resets the pixel counter and starts the translucent append pass
void oitBeginAppendPass();
// Makes the previous translucent modifier volume steps visible to the next ones
void oitAppendBarrier();
void drawTrModVol(ModVolMode mode, int cullMode, uint32_t firstTriangle, uint32_t triangleCount, bool naomi2 = false);
void oitResolve(bool dithering);
// 2 words per translucent polygon (tsp/isp/pcw, tsp1), see the Vulkan OIT renderer
void oitUploadPolyParams(const uint32_t *data, size_t words);
void setPolyNumber(int polyNumber);
bool oitFrameActive();

// Called by the ImGui driver when the menu is open, to draw the last emulated frame behind it
void setLastFrameCallback(void (*callback)());
void drawLastFrame();

// Tile memory per-pixel mode: merge the two farthest layers into one when a pixel is full (otherwise the
// farthest is dropped)
void setTileMerge(bool enabled);

// MetalFX spatial upscaling: upscale the game render target to outWidth x outHeight (the size it's shown at,
// in texture orientation) when the next screen pass starts; presentTexture(nullptr, ...) then shows the
// upscaled image. Call before every beginScreenPass, with 0 x 0 for no upscaling. Does nothing if MetalFX is
// unavailable or the game image isn't smaller than the output.
void requestUpscale(int outWidth, int outHeight);

// Start (or continue) the drawable's render pass, clearing it to black. false if no drawable is available.
bool beginScreenPass();

// Draw a texture (or the game target if null) as a quad into the drawable, followed by whatever the
// ImGui driver draws in the same pass. quad = 4 vertices x (x, y, z, u, v) in Vulkan-style NDC (y down).
bool presentTexture(Handle texture, int viewX, int viewY, int viewWidth, int viewHeight,
		const float *quad, bool rotate, bool nearest, bool ignoreAlpha);

// ---- Screen on the Metal 4 queue ----
// true when the drawable is rendered and presented through the Metal 4 queue (the classic queue is then unused)
bool screenUsesMetal4();
// Metal 4 only: draws the ImGui draw data into the drawable (after the last frame if drawLastFrame)
bool drawImGui(ImDrawData *drawData, bool drawLastFrame);
// Metal 4 only: submits the screen pass and presents the drawable (id<CAMetalDrawable>). false if not in Metal 4 mode.
// minDuration: shown at least that long after the previous drawable (frame pacing), 0 = as soon as possible.
bool presentDrawable(void *drawable, double minDuration);
}
