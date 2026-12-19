/*
	Metal GPU layer of the native Metal renderer: MSL library, pipelines, textures, game render target
	and screen quad. The game logic lives in metal_renderer.cpp (plain C++, see metal_rhi.h).
	GPL-2.0-or-later, see metal_context.h
*/
#include "metal_rhi.h"
#include "metal_context.h"
#include "metal_shaders.h"
#include "log/Log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace metal
{
namespace
{

struct State
{
	id<MTLLibrary> library = nil;
	MTLVertexDescriptor *vertexDescriptor = nil;
	id<MTLTexture> dummy = nil;				// 1x1 white, bound when a shader needs a texture and there is none
	id<MTLTexture> gameColor = nil;
	id<MTLTexture> gameDepth = nil;
	id<MTLTexture> rttDepth = nil;
	bool currentIsRtt = false;
	int rttPasses = 0;
	int gameWidth = 0;
	int gameHeight = 0;
	int targetWidth = 0;	// size of the current pass
	int targetHeight = 0;
	id<MTLCommandBuffer> commandBuffer = nil;
	id<MTLRenderCommandEncoder> encoder = nil;
	id<MTLBuffer> vertexBuffer = nil;
	id<MTLBuffer> indexBuffer = nil;
	id<MTLBuffer> modVolBuffer = nil;
	MTLVertexDescriptor *modVolDescriptor = nil;		// float3 positions in buffer 2
	MTLVertexDescriptor *modVolFinalDescriptor = nil;	// positions of the main vertices (buffer 0)
	id<MTLRenderPipelineState> modVolPipeline = nil;
	id<MTLRenderPipelineState> modVolFinalPipeline = nil;
	id<MTLDepthStencilState> modVolStates[5] = {};
	id<MTLRenderPipelineState> depthPassPipeline = nil;
	id<MTLDepthStencilState> depthPassState = nil;
	bool modVolInit = false;
	bool statePipelineOk = true;
	bool triangleList = false;
	std::unordered_map<uint32_t, id<MTLRenderPipelineState>> pipelines;
	std::unordered_map<uint32_t, id<MTLDepthStencilState>> depthStates;
	std::unordered_map<uint32_t, id<MTLSamplerState>> samplers;
	std::unordered_map<uint32_t, id<MTLRenderPipelineState>> quadPipelines;
	std::vector<id<MTLTexture>> pendingMipmaps;	// generated in one blit pass at the start of the next game frame
	// performance counters (logged every kStatFrames game frames)
	std::chrono::steady_clock::time_point frameStart;
	double encodeMs = 0;
	double processMs = 0;
	double presentMs = 0;
	std::chrono::steady_clock::time_point statStart = std::chrono::steady_clock::now();
	std::atomic<double> gpuMs{0};
	std::atomic<int> gpuFrames{0};
	int frames = 0;
	int draws = 0;
	int textureUploads = 0;
	int mipmapTextures = 0;
	int newPipelines = 0;
};

constexpr int kStatFrames = 120;

State *g = nullptr;

constexpr MTLPixelFormat kDepthStencilFormat = MTLPixelFormatDepth32Float_Stencil8;

void setBool(MTLFunctionConstantValues *cv, bool value, NSUInteger index) {
	[cv setConstantValue:&value type:MTLDataTypeBool atIndex:index];
}

void setInt(MTLFunctionConstantValues *cv, int value, NSUInteger index) {
	[cv setConstantValue:&value type:MTLDataTypeInt atIndex:index];
}

MTLBlendFactor blendFactor(int instr, bool src)
{
	switch (instr)
	{
	case 0: return MTLBlendFactorZero;
	case 1: return MTLBlendFactorOne;
	case 2: return src ? MTLBlendFactorDestinationColor : MTLBlendFactorSourceColor;
	case 3: return src ? MTLBlendFactorOneMinusDestinationColor : MTLBlendFactorOneMinusSourceColor;
	case 4: return MTLBlendFactorSourceAlpha;
	case 5: return MTLBlendFactorOneMinusSourceAlpha;
	case 6: return MTLBlendFactorDestinationAlpha;
	case 7: return MTLBlendFactorOneMinusDestinationAlpha;
	default: return MTLBlendFactorZero;
	}
}

MTLCompareFunction depthCompare(int mode)
{
	static const MTLCompareFunction table[] = {
		MTLCompareFunctionNever,
		MTLCompareFunctionLess,
		MTLCompareFunctionEqual,
		MTLCompareFunctionLessEqual,
		MTLCompareFunctionGreater,
		MTLCompareFunctionNotEqual,
		MTLCompareFunctionGreaterEqual,
		MTLCompareFunctionAlways,
	};
	return table[mode & 7];
}

uint32_t pipelineKey(const DrawState& s)
{
	uint32_t k = 0;
	k |= (uint32_t)s.gouraud << 0;
	k |= (uint32_t)s.alphaTest << 1;
	k |= (uint32_t)s.insideClip << 2;
	k |= (uint32_t)s.useAlpha << 3;
	k |= (uint32_t)s.texture << 4;
	k |= (uint32_t)s.ignoreTexAlpha << 5;
	k |= (uint32_t)s.offset << 6;
	k |= (uint32_t)s.bumpmap << 7;
	k |= (uint32_t)s.clamping << 8;
	k |= (uint32_t)s.trilinear << 9;
	k |= (uint32_t)s.dithering << 10;
	k |= (uint32_t)(s.shaderInstr & 3) << 11;
	k |= (uint32_t)(s.fog & 3) << 13;
	k |= (uint32_t)(s.palette & 3) << 15;
	k |= (uint32_t)(s.srcBlend & 7) << 17;
	k |= (uint32_t)(s.dstBlend & 7) << 20;
	return k;
}

id<MTLRenderPipelineState> getPipeline(const DrawState& s)
{
	const uint32_t key = pipelineKey(s);
	auto it = g->pipelines.find(key);
	if (it != g->pipelines.end())
		return it->second;

	MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
	setBool(cv, s.gouraud, 0);
	setBool(cv, s.alphaTest, 1);
	setBool(cv, s.insideClip, 2);
	setBool(cv, s.useAlpha, 3);
	setBool(cv, s.texture, 4);
	setBool(cv, s.ignoreTexAlpha, 5);
	setBool(cv, s.offset, 6);
	setBool(cv, s.bumpmap, 7);
	setBool(cv, s.clamping, 8);
	setBool(cv, s.trilinear, 9);
	setBool(cv, s.dithering, 10);
	setInt(cv, s.shaderInstr, 11);
	setInt(cv, s.fog, 12);
	setInt(cv, s.palette, 13);

	NSError *error = nil;
	id<MTLFunction> vs = [g->library newFunctionWithName:@"mainVertex" constantValues:cv error:&error];
	id<MTLFunction> fs = nil;
	if (vs != nil)
		fs = [g->library newFunctionWithName:@"mainFragment" constantValues:cv error:&error];
	id<MTLRenderPipelineState> pipeline = nil;
	if (vs != nil && fs != nil)
	{
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = vs;
		d.fragmentFunction = fs;
		d.vertexDescriptor = g->vertexDescriptor;
		d.depthAttachmentPixelFormat = kDepthStencilFormat;
		d.stencilAttachmentPixelFormat = kDepthStencilFormat;
		MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
		ca.pixelFormat = MTLPixelFormatRGBA8Unorm;
		ca.blendingEnabled = YES;
		ca.sourceRGBBlendFactor = blendFactor(s.srcBlend, true);
		ca.destinationRGBBlendFactor = blendFactor(s.dstBlend, false);
		ca.rgbBlendOperation = MTLBlendOperationAdd;
		ca.sourceAlphaBlendFactor = blendFactor(s.srcBlend, true);
		ca.destinationAlphaBlendFactor = blendFactor(s.dstBlend, false);
		ca.alphaBlendOperation = MTLBlendOperationAdd;
		ca.writeMask = MTLColorWriteMaskAll;
		pipeline = [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:&error];
	}
	if (pipeline == nil)
		ERROR_LOG(RENDERER, "Metal: pipeline creation failed (key %x): %s", key,
				error != nil ? [[error localizedDescription] UTF8String] : "?");
	g->pipelines[key] = pipeline;
	g->newPipelines++;
	return pipeline;
}

id<MTLDepthStencilState> getDepthState(const DrawState& s)
{
	const uint32_t key = (uint32_t)(s.depthFunc & 7) | ((uint32_t)s.depthWrite << 3) | ((uint32_t)(s.stencilMode & 3) << 4);
	auto it = g->depthStates.find(key);
	if (it != g->depthStates.end())
		return it->second;
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = depthCompare(s.depthFunc);
	dd.depthWriteEnabled = s.depthWrite;
	if (s.stencilMode != 0)
	{
		MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
		sd.stencilCompareFunction = MTLCompareFunctionAlways;
		sd.stencilFailureOperation = MTLStencilOperationKeep;
		sd.depthFailureOperation = MTLStencilOperationKeep;
		sd.depthStencilPassOperation = MTLStencilOperationReplace;
		sd.readMask = 0;
		sd.writeMask = 0x80;
		dd.frontFaceStencil = sd;
		dd.backFaceStencil = sd;
	}
	id<MTLDepthStencilState> state = [MetalContext::Instance()->getDevice() newDepthStencilStateWithDescriptor:dd];
	g->depthStates[key] = state;
	return state;
}

id<MTLSamplerState> getSampler(const SamplerDesc& sd)
{
	const int aniso = std::clamp(sd.anisotropy, 1, 16);
	const uint32_t key = (uint32_t)sd.linear | ((uint32_t)sd.mipLinear << 1) | ((uint32_t)sd.clampU << 2)
			| ((uint32_t)sd.clampV << 3) | ((uint32_t)sd.flipU << 4) | ((uint32_t)sd.flipV << 5) | ((uint32_t)aniso << 8);
	auto it = g->samplers.find(key);
	if (it != g->samplers.end())
		return it->second;
	MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
	d.minFilter = sd.linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
	d.magFilter = d.minFilter;
	d.mipFilter = sd.mipLinear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
	d.sAddressMode = sd.clampU ? MTLSamplerAddressModeClampToEdge
			: sd.flipU ? MTLSamplerAddressModeMirrorRepeat : MTLSamplerAddressModeRepeat;
	d.tAddressMode = sd.clampV ? MTLSamplerAddressModeClampToEdge
			: sd.flipV ? MTLSamplerAddressModeMirrorRepeat : MTLSamplerAddressModeRepeat;
	d.maxAnisotropy = aniso;
	id<MTLSamplerState> state = [MetalContext::Instance()->getDevice() newSamplerStateWithDescriptor:d];
	g->samplers[key] = state;
	return state;
}

id<MTLRenderPipelineState> getQuadPipeline(bool rotate, bool ignoreAlpha, MTLPixelFormat format)
{
	const uint32_t key = (uint32_t)rotate | ((uint32_t)ignoreAlpha << 1) | ((uint32_t)format << 8);
	auto it = g->quadPipelines.find(key);
	if (it != g->quadPipelines.end())
		return it->second;
	MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
	setBool(cv, rotate, 20);
	setBool(cv, ignoreAlpha, 21);
	NSError *error = nil;
	id<MTLFunction> vs = [g->library newFunctionWithName:@"quadVertex" constantValues:cv error:&error];
	id<MTLFunction> fs = nil;
	if (vs != nil)
		fs = [g->library newFunctionWithName:@"quadFragment" constantValues:cv error:&error];
	id<MTLRenderPipelineState> pipeline = nil;
	if (vs != nil && fs != nil)
	{
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = vs;
		d.fragmentFunction = fs;
		d.colorAttachments[0].pixelFormat = format;
		d.colorAttachments[0].blendingEnabled = NO;
		pipeline = [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:&error];
	}
	if (pipeline == nil)
		ERROR_LOG(RENDERER, "Metal: quad pipeline creation failed: %s",
				error != nil ? [[error localizedDescription] UTF8String] : "?");
	g->quadPipelines[key] = pipeline;
	return pipeline;
}

bool createGameTargets(int width, int height)
{
	MetalContext *ctx = MetalContext::Instance();
	MTLTextureDescriptor *cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			width:width height:height mipmapped:NO];
	cd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	cd.storageMode = MTLStorageModePrivate;
	MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kDepthStencilFormat
			width:width height:height mipmapped:NO];
	dd.usage = MTLTextureUsageRenderTarget;
	dd.storageMode = MTLStorageModePrivate;
	id<MTLTexture> color = [ctx->getDevice() newTextureWithDescriptor:cd];
	id<MTLTexture> depth = [ctx->getDevice() newTextureWithDescriptor:dd];
	if (color == nil || depth == nil) {
		ERROR_LOG(RENDERER, "Metal: can't create the %d x %d game render target", width, height);
		return false;
	}
	g->gameColor = color;
	g->gameDepth = depth;
	g->gameWidth = width;
	g->gameHeight = height;
	NOTICE_LOG(RENDERER, "Metal: game render target %d x %d", width, height);
	return true;
}

// kind: 0 = volume (stencil only), 1 = final (darken), 2 = depth pass (main vertices, depth only)
id<MTLRenderPipelineState> makeModVolPipeline(int kind)
{
	const bool final = kind == 1;
	NSError *error = nil;
	id<MTLFunction> vs = [g->library newFunctionWithName:@"modVolVertex"];
	id<MTLFunction> fs = [g->library newFunctionWithName:@"modVolFragment"];
	if (vs == nil || fs == nil)
		return nil;
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = vs;
	d.fragmentFunction = fs;
	d.vertexDescriptor = kind != 0 ? g->modVolFinalDescriptor : g->modVolDescriptor;
	d.depthAttachmentPixelFormat = kDepthStencilFormat;
	d.stencilAttachmentPixelFormat = kDepthStencilFormat;
	MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
	ca.pixelFormat = MTLPixelFormatRGBA8Unorm;
	if (final)
	{
		ca.blendingEnabled = YES;
		ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
		ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
		ca.sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
		ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
		ca.writeMask = MTLColorWriteMaskAll;
	}
	else
	{
		ca.blendingEnabled = NO;
		ca.writeMask = MTLColorWriteMaskNone;
	}
	id<MTLRenderPipelineState> pipeline = [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:&error];
	if (pipeline == nil)
		ERROR_LOG(RENDERER, "Metal: modifier volume pipeline creation failed: %s",
				error != nil ? [[error localizedDescription] UTF8String] : "?");
	return pipeline;
}

// Same stencil logic as the Vulkan renderer (pipeline.cpp, CreateModVolPipeline).
// Bit 0x80: set by opaque/punch-through polygons that can be shadowed. Bits 0-1: volume state.
id<MTLDepthStencilState> makeModVolState(int mode)
{
	MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthWriteEnabled = NO;
	dd.depthCompareFunction = MTLCompareFunctionAlways;
	switch (mode)
	{
	case 0: // Xor: invert bit 1 for each surface in front of the geometry
		sd.stencilCompareFunction = MTLCompareFunctionAlways;
		sd.stencilFailureOperation = MTLStencilOperationKeep;
		sd.depthFailureOperation = MTLStencilOperationKeep;
		sd.depthStencilPassOperation = MTLStencilOperationInvert;
		sd.readMask = 0;
		sd.writeMask = 2;
		dd.depthCompareFunction = MTLCompareFunctionGreater;
		break;
	case 1: // Or: set bit 1
		sd.stencilCompareFunction = MTLCompareFunctionAlways;
		sd.stencilFailureOperation = MTLStencilOperationKeep;
		sd.depthFailureOperation = MTLStencilOperationKeep;
		sd.depthStencilPassOperation = MTLStencilOperationReplace;
		sd.readMask = 2;
		sd.writeMask = 2;
		dd.depthCompareFunction = MTLCompareFunctionGreater;
		break;
	case 2: // Inclusion
		sd.stencilCompareFunction = MTLCompareFunctionLessEqual;
		sd.stencilFailureOperation = MTLStencilOperationZero;
		sd.depthFailureOperation = MTLStencilOperationZero;
		sd.depthStencilPassOperation = MTLStencilOperationReplace;
		sd.readMask = 3;
		sd.writeMask = 3;
		break;
	case 3: // Exclusion
		sd.stencilCompareFunction = MTLCompareFunctionEqual;
		sd.stencilFailureOperation = MTLStencilOperationZero;
		sd.depthFailureOperation = MTLStencilOperationZero;
		sd.depthStencilPassOperation = MTLStencilOperationKeep;
		sd.readMask = 3;
		sd.writeMask = 3;
		break;
	default: // Final: shade where 0x81 (shadowable and inside), clear the volume bits everywhere
		sd.stencilCompareFunction = MTLCompareFunctionEqual;
		sd.stencilFailureOperation = MTLStencilOperationZero;
		sd.depthFailureOperation = MTLStencilOperationZero;
		sd.depthStencilPassOperation = MTLStencilOperationZero;
		sd.readMask = 0x81;
		sd.writeMask = 3;
		break;
	}
	dd.frontFaceStencil = sd;
	dd.backFaceStencil = sd;
	return [MetalContext::Instance()->getDevice() newDepthStencilStateWithDescriptor:dd];
}

bool initModVols()
{
	if (g->modVolInit)
		return g->modVolPipeline != nil && g->modVolFinalPipeline != nil;
	g->modVolInit = true;
	MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
	vd.attributes[0].format = MTLVertexFormatFloat3;
	vd.attributes[0].offset = 0;
	vd.attributes[0].bufferIndex = 2;
	vd.layouts[2].stride = 12;
	vd.layouts[2].stepFunction = MTLVertexStepFunctionPerVertex;
	g->modVolDescriptor = vd;
	MTLVertexDescriptor *fd = [MTLVertexDescriptor vertexDescriptor];
	fd.attributes[0].format = MTLVertexFormatFloat3;
	fd.attributes[0].offset = 0;
	fd.attributes[0].bufferIndex = 0;
	fd.layouts[0].stride = kVertexStride;
	fd.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
	g->modVolFinalDescriptor = fd;
	g->modVolPipeline = makeModVolPipeline(0);
	g->modVolFinalPipeline = makeModVolPipeline(1);
	g->depthPassPipeline = makeModVolPipeline(2);
	MTLDepthStencilDescriptor *dp = [MTLDepthStencilDescriptor new];
	dp.depthCompareFunction = MTLCompareFunctionGreaterEqual;
	dp.depthWriteEnabled = YES;
	g->depthPassState = [MetalContext::Instance()->getDevice() newDepthStencilStateWithDescriptor:dp];
	for (int i = 0; i < 5; i++)
		g->modVolStates[i] = makeModVolState(i);
	if (g->modVolPipeline != nil && g->modVolFinalPipeline != nil)
		NOTICE_LOG(RENDERER, "Metal: modifier volume pipelines ready");
	return g->modVolPipeline != nil && g->modVolFinalPipeline != nil;
}

}	// namespace

bool init()
{
	MetalContext *ctx = MetalContext::Instance();
	if (ctx == nullptr)
		return false;
	term();
	g = new State();

	NSError *error = nil;
	MTLCompileOptions *options = [MTLCompileOptions new];
	g->library = [ctx->getDevice() newLibraryWithSource:[NSString stringWithUTF8String:kMetalShaderSource]
												 options:options
												   error:&error];
	if (g->library == nil) {
		ERROR_LOG(RENDERER, "Metal: MSL compilation failed: %s", [[error localizedDescription] UTF8String]);
		delete g;
		g = nullptr;
		return false;
	}

	MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
	// struct Vertex (hw/pvr/ta_ctx.h): pos float3 @0, base color @12, offset color @16, uv float2 @20
	vd.attributes[0].format = MTLVertexFormatFloat3;
	vd.attributes[0].offset = 0;
	vd.attributes[0].bufferIndex = 0;
	vd.attributes[1].format = MTLVertexFormatUChar4Normalized;
	vd.attributes[1].offset = 12;
	vd.attributes[1].bufferIndex = 0;
	vd.attributes[2].format = MTLVertexFormatUChar4Normalized;
	vd.attributes[2].offset = 16;
	vd.attributes[2].bufferIndex = 0;
	vd.attributes[3].format = MTLVertexFormatFloat2;
	vd.attributes[3].offset = 20;
	vd.attributes[3].bufferIndex = 0;
	vd.layouts[0].stride = kVertexStride;
	vd.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
	g->vertexDescriptor = vd;

	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			width:1 height:1 mipmapped:NO];
	td.usage = MTLTextureUsageShaderRead;
	g->dummy = [ctx->getDevice() newTextureWithDescriptor:td];
	const uint32_t white = 0xFFFFFFFF;
	[g->dummy replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&white bytesPerRow:4];

	NOTICE_LOG(RENDERER, "Metal: MSL library compiled");
	return true;
}

void term()
{
	if (g == nullptr)
		return;
	endGameFrame();
	delete g;
	g = nullptr;
}

Handle createTexture(int width, int height, int mipLevels, TexFormat format)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr || width < 1 || height < 1)
		return nullptr;
	MTLTextureDescriptor *td = [MTLTextureDescriptor
			texture2DDescriptorWithPixelFormat:(format == TexFormat::R8 ? MTLPixelFormatR8Unorm : MTLPixelFormatRGBA8Unorm)
			width:width height:height mipmapped:NO];
	td.mipmapLevelCount = mipLevels < 1 ? 1 : mipLevels;
	td.usage = MTLTextureUsageShaderRead;
	if (mipLevels > 1)
		td.usage |= MTLTextureUsageRenderTarget;	// needed by generateMipmaps
	id<MTLTexture> texture = [ctx->getDevice() newTextureWithDescriptor:td];
	if (texture == nil)
		return nullptr;
	g->textureUploads++;
	return (Handle)CFBridgingRetain(texture);
}

void uploadTextureLevel(Handle handle, int level, int width, int height, const void *data, size_t bytesPerRow)
{
	if (handle == nullptr || data == nullptr)
		return;
	id<MTLTexture> texture = (__bridge id<MTLTexture>)handle;
	[texture replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:level withBytes:data bytesPerRow:bytesPerRow];
}

void generateMipmaps(Handle handle)
{
	if (g == nullptr || handle == nullptr)
		return;
	g->pendingMipmaps.push_back((__bridge id<MTLTexture>)handle);
}

void noteProcessTime(double milliseconds)
{
	if (g != nullptr)
		g->processMs += milliseconds;
}

void notePresentTime(double milliseconds)
{
	if (g != nullptr)
		g->presentMs += milliseconds;
}

static void flushMipmaps()
{
	MetalContext *ctx = MetalContext::Instance();
	if (g->pendingMipmaps.empty() || ctx == nullptr)
		return;
	id<MTLCommandBuffer> cb = [ctx->getQueue() commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	for (id<MTLTexture> texture : g->pendingMipmaps)
		[blit generateMipmapsForTexture:texture];
	[blit endEncoding];
	[cb commit];
	g->mipmapTextures += (int)g->pendingMipmaps.size();
	g->pendingMipmaps.clear();
}

void releaseHandle(Handle handle)
{
	if (handle == nullptr)
		return;
	id object = CFBridgingRelease(handle);
	object = nil;
}

static bool beginFrameInto(id<MTLTexture> color, id<MTLTexture> depth, int width, int height, bool clear);

bool beginGameFrame(int width, int height, bool clear)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr || width < 1 || height < 1)
		return false;
	endGameFrame();
	if (g->gameColor == nil || g->gameWidth != width || g->gameHeight != height)
	{
		if (!createGameTargets(width, height))
			return false;
		clear = true;
	}
	g->currentIsRtt = false;
	return beginFrameInto(g->gameColor, g->gameDepth, width, height, clear);
}

Handle createRenderTexture(int width, int height)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr || width < 1 || height < 1)
		return nullptr;
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			width:width height:height mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	td.storageMode = MTLStorageModePrivate;
	id<MTLTexture> texture = [ctx->getDevice() newTextureWithDescriptor:td];
	if (texture == nil)
		return nullptr;
	return (Handle)CFBridgingRetain(texture);
}

bool beginTextureFrame(Handle target, int width, int height)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr || target == nullptr || width < 1 || height < 1)
		return false;
	endGameFrame();
	if (g->rttDepth == nil || (int)g->rttDepth.width < width || (int)g->rttDepth.height < height)
	{
		const int w = g->rttDepth == nil ? width : std::max(width, (int)g->rttDepth.width);
		const int h = g->rttDepth == nil ? height : std::max(height, (int)g->rttDepth.height);
		MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kDepthStencilFormat
				width:w height:h mipmapped:NO];
		dd.usage = MTLTextureUsageRenderTarget;
		dd.storageMode = MTLStorageModePrivate;
		g->rttDepth = [ctx->getDevice() newTextureWithDescriptor:dd];
		if (g->rttDepth == nil)
			return false;
	}
	g->currentIsRtt = true;
	return beginFrameInto((__bridge id<MTLTexture>)target, g->rttDepth, width, height, true);
}

bool readRenderTexture(Handle handle, int width, int height, void *dst)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr || dst == nullptr)
		return false;
	endGameFrame();
	id<MTLTexture> texture = handle != nullptr ? (__bridge id<MTLTexture>)handle : g->gameColor;
	if (texture == nil || width < 1 || height < 1 || width > (int)texture.width || height > (int)texture.height)
		return false;
	const NSUInteger bytesPerRow = (NSUInteger)width * 4;
	id<MTLBuffer> buffer = [ctx->getDevice() newBufferWithLength:bytesPerRow * height options:MTLResourceStorageModeShared];
	if (buffer == nil)
		return false;
	id<MTLCommandBuffer> cb = [ctx->getQueue() commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
			   sourceSize:MTLSizeMake(width, height, 1) toBuffer:buffer destinationOffset:0
	  destinationBytesPerRow:bytesPerRow destinationBytesPerImage:bytesPerRow * height];
	[blit endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	memcpy(dst, buffer.contents, bytesPerRow * height);
	return true;
}

static bool beginFrameInto(id<MTLTexture> color, id<MTLTexture> depth, int width, int height, bool clear)
{
	MetalContext *ctx = MetalContext::Instance();
	g->frameStart = std::chrono::steady_clock::now();
	flushMipmaps();
	g->commandBuffer = [ctx->getQueue() commandBuffer];
	if (g->commandBuffer == nil)
		return false;

	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = color;
	rp.colorAttachments[0].loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	rp.depthAttachment.texture = depth;
	rp.depthAttachment.loadAction = MTLLoadActionClear;
	rp.depthAttachment.storeAction = MTLStoreActionDontCare;
	rp.depthAttachment.clearDepth = 0.0;
	rp.stencilAttachment.texture = depth;
	rp.stencilAttachment.loadAction = MTLLoadActionClear;
	rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
	rp.stencilAttachment.clearStencil = 0;

	g->encoder = [g->commandBuffer renderCommandEncoderWithDescriptor:rp];
	if (g->encoder == nil) {
		g->commandBuffer = nil;
		return false;
	}
	g->targetWidth = width;
	g->targetHeight = height;
	MTLViewport viewport = { 0.0, 0.0, (double)width, (double)height, 0.0, 1.0 };
	[g->encoder setViewport:viewport];
	[g->encoder setScissorRect:(MTLScissorRect){ 0, 0, (NSUInteger)width, (NSUInteger)height }];
	// Same as the Vulkan renderer (counter-clockwise). The vertex shader's y flip only compensates for
	// Metal's y-up NDC: the triangles end up at the same window positions, and both APIs determine the
	// winding in window coordinates.
	[g->encoder setFrontFacingWinding:MTLWindingCounterClockwise];
	[g->encoder setFragmentTexture:g->dummy atIndex:0];
	[g->encoder setFragmentSamplerState:getSampler(SamplerDesc()) atIndex:0];
	g->statePipelineOk = true;
	return true;
}

void endGameFrame()
{
	if (g == nullptr)
		return;
	if (g->encoder != nil) {
		[g->encoder endEncoding];
		g->encoder = nil;
	}
	if (g->commandBuffer != nil) {
		State *state = g;
		[g->commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
			if (g != state)
				return;
			const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
			double expected = state->gpuMs.load();
			while (!state->gpuMs.compare_exchange_weak(expected, expected + ms)) {}
			state->gpuFrames++;
		}];
		[g->commandBuffer commit];
		g->commandBuffer = nil;
		g->encodeMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g->frameStart).count();
		if (g->currentIsRtt)
			g->rttPasses++;
		else if (++g->frames >= kStatFrames)
		{
			const auto now = std::chrono::steady_clock::now();
			const double wallS = std::chrono::duration<double>(now - g->statStart).count();
			g->statStart = now;
			double waitMs = 0, maxWaitMs = 0, presentWallMs = 0;
			int presents = 0;
			MetalContext::Instance()->takeStats(waitMs, maxWaitMs, presents, presentWallMs);
			const int gf = g->gpuFrames.load() > 0 ? g->gpuFrames.load() : 1;
			INFO_LOG(RENDERER, "Metal perf: %.1f rendered fps, %.1f presented fps | per frame: process %.2f ms, encode %.2f ms, Present %.2f ms, drawable wait %.2f ms (max %.1f), GPU %.2f ms | %.0f draws, %d tex uploads, %d mipmapped, %d new pipelines, %d RTT passes, target %dx%d",
					g->frames / wallS, presentWallMs > 0 ? (presents - 1) * 1000.0 / presentWallMs : 0.0,
					g->processMs / g->frames, g->encodeMs / g->frames, g->presentMs / g->frames,
					presents > 0 ? waitMs / presents : 0.0, maxWaitMs, g->gpuMs.load() / gf,
					(double)g->draws / g->frames, g->textureUploads, g->mipmapTextures, g->newPipelines, g->rttPasses, g->gameWidth, g->gameHeight);
			g->rttPasses = 0;
			g->frames = g->draws = g->textureUploads = g->mipmapTextures = g->newPipelines = 0;
			g->encodeMs = g->processMs = g->presentMs = 0;
			g->gpuMs = 0;
			g->gpuFrames = 0;
		}
	}
	g->vertexBuffer = nil;
	g->indexBuffer = nil;
	g->modVolBuffer = nil;
}

bool gameFrameActive() {
	return g != nullptr && g->encoder != nil;
}

bool hasGameTarget() {
	return g != nullptr && g->gameColor != nil;
}

void uploadGeometry(const void *vertices, size_t vertexBytes, const void *indices, size_t indexBytes)
{
	if (!gameFrameActive())
		return;
	id<MTLDevice> device = MetalContext::Instance()->getDevice();
	g->vertexBuffer = vertexBytes != 0 ? [device newBufferWithBytes:vertices length:vertexBytes options:MTLResourceStorageModeShared] : nil;
	g->indexBuffer = indexBytes != 0 ? [device newBufferWithBytes:indices length:indexBytes options:MTLResourceStorageModeShared] : nil;
	if (g->vertexBuffer != nil)
		[g->encoder setVertexBuffer:g->vertexBuffer offset:0 atIndex:0];
}

void setFrameUniforms(const VertexUniforms& vertex, const FragmentUniforms& fragment, Handle fogTexture, Handle paletteTexture)
{
	if (!gameFrameActive())
		return;
	[g->encoder setVertexBytes:&vertex length:sizeof(vertex) atIndex:1];
	[g->encoder setFragmentBytes:&fragment length:sizeof(fragment) atIndex:0];
	SamplerDesc fogSampler;
	fogSampler.linear = true;
	fogSampler.clampU = fogSampler.clampV = true;
	SamplerDesc palSampler;
	palSampler.clampU = palSampler.clampV = true;
	[g->encoder setFragmentTexture:(fogTexture != nullptr ? (__bridge id<MTLTexture>)fogTexture : g->dummy) atIndex:1];
	[g->encoder setFragmentSamplerState:getSampler(fogSampler) atIndex:1];
	[g->encoder setFragmentTexture:(paletteTexture != nullptr ? (__bridge id<MTLTexture>)paletteTexture : g->dummy) atIndex:2];
	[g->encoder setFragmentSamplerState:getSampler(palSampler) atIndex:2];
}

void setScissor(int x, int y, int width, int height)
{
	if (!gameFrameActive())
		return;
	// the scissor must stay inside the render target
	if (x < 0) { width += x; x = 0; }
	if (y < 0) { height += y; y = 0; }
	if (x > g->targetWidth) x = g->targetWidth;
	if (y > g->targetHeight) y = g->targetHeight;
	if (width > g->targetWidth - x) width = g->targetWidth - x;
	if (height > g->targetHeight - y) height = g->targetHeight - y;
	if (width < 0) width = 0;
	if (height < 0) height = 0;
	[g->encoder setScissorRect:(MTLScissorRect){ (NSUInteger)x, (NSUInteger)y, (NSUInteger)width, (NSUInteger)height }];
}

void setPolyConstants(const PolyConstants& constants)
{
	if (!gameFrameActive())
		return;
	[g->encoder setFragmentBytes:&constants length:sizeof(constants) atIndex:1];
}

void setState(const DrawState& state)
{
	if (!gameFrameActive())
		return;
	id<MTLRenderPipelineState> pipeline = getPipeline(state);
	g->statePipelineOk = pipeline != nil;
	if (pipeline == nil)
		return;
	[g->encoder setRenderPipelineState:pipeline];
	[g->encoder setDepthStencilState:getDepthState(state)];
	[g->encoder setCullMode:state.cullMode == 3 ? MTLCullModeBack : state.cullMode == 2 ? MTLCullModeFront : MTLCullModeNone];
	[g->encoder setStencilReferenceValue:state.stencilMode == 2 ? 0x80 : 0];
	g->triangleList = state.triangleList;
}

void bindTexture(Handle texture, const SamplerDesc& sampler)
{
	if (!gameFrameActive())
		return;
	[g->encoder setFragmentTexture:(texture != nullptr ? (__bridge id<MTLTexture>)texture : g->dummy) atIndex:0];
	[g->encoder setFragmentSamplerState:getSampler(sampler) atIndex:0];
}

void drawIndexed(uint32_t firstIndex, uint32_t indexCount)
{
	if (!gameFrameActive() || !g->statePipelineOk || g->indexBuffer == nil || g->vertexBuffer == nil)
		return;
	if ((size_t)(firstIndex + indexCount) * 4 > g->indexBuffer.length)
		return;
	g->draws++;
	[g->encoder drawIndexedPrimitives:g->triangleList ? MTLPrimitiveTypeTriangle : MTLPrimitiveTypeTriangleStrip
						   indexCount:indexCount
							indexType:MTLIndexTypeUInt32
						  indexBuffer:g->indexBuffer
					indexBufferOffset:(NSUInteger)firstIndex * 4];
}

bool beginScreenPass()
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr)
		return false;
	// make sure the offscreen frame is submitted before the drawable's command buffer
	endGameFrame();
	return ctx->beginRenderPass(MTLClearColorMake(0, 0, 0, 1)) != nil;
}

void uploadModVolGeometry(const void *triangles, size_t bytes)
{
	if (!gameFrameActive())
		return;
	g->modVolBuffer = bytes != 0 ? [MetalContext::Instance()->getDevice() newBufferWithBytes:triangles length:bytes options:MTLResourceStorageModeShared] : nil;
	if (g->modVolBuffer != nil)
		[g->encoder setVertexBuffer:g->modVolBuffer offset:0 atIndex:2];
}

void drawModVol(ModVolMode mode, int cullMode, uint32_t firstTriangle, uint32_t triangleCount)
{
	if (!gameFrameActive() || g->modVolBuffer == nil || triangleCount == 0 || !initModVols())
		return;
	if ((size_t)(firstTriangle + triangleCount) * 36 > g->modVolBuffer.length)
		return;
	const int m = (int)mode;
	[g->encoder setRenderPipelineState:g->modVolPipeline];
	[g->encoder setDepthStencilState:g->modVolStates[m]];
	[g->encoder setStencilReferenceValue:m == 2 || m == 3 ? 1 : 2];
	[g->encoder setCullMode:cullMode == 3 ? MTLCullModeBack : cullMode == 2 ? MTLCullModeFront : MTLCullModeNone];
	g->statePipelineOk = false;	// the next polygon must set its own pipeline
	g->draws++;
	[g->encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:firstTriangle * 3 vertexCount:triangleCount * 3];
}

void drawDepthPass(int cullMode, uint32_t firstIndex, uint32_t indexCount)
{
	if (!gameFrameActive() || g->indexBuffer == nil || g->vertexBuffer == nil || indexCount == 0 || !initModVols()
			|| g->depthPassPipeline == nil)
		return;
	if ((size_t)(firstIndex + indexCount) * 4 > g->indexBuffer.length)
		return;
	[g->encoder setRenderPipelineState:g->depthPassPipeline];
	[g->encoder setDepthStencilState:g->depthPassState];
	[g->encoder setCullMode:cullMode == 3 ? MTLCullModeBack : cullMode == 2 ? MTLCullModeFront : MTLCullModeNone];
	const float unused = 0.f;
	[g->encoder setFragmentBytes:&unused length:sizeof(unused) atIndex:3];
	g->statePipelineOk = false;
	g->draws++;
	[g->encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
						   indexCount:indexCount
							indexType:MTLIndexTypeUInt32
						  indexBuffer:g->indexBuffer
					indexBufferOffset:(NSUInteger)firstIndex * 4];
}

static void (*lastFrameCallback)() = nullptr;

void setLastFrameCallback(void (*callback)()) {
	lastFrameCallback = callback;
}

void drawLastFrame()
{
	if (lastFrameCallback != nullptr && g != nullptr)
		lastFrameCallback();
}

void drawModVolFinal(float shadowAlpha)
{
	if (!gameFrameActive() || g->indexBuffer == nil || g->vertexBuffer == nil || !initModVols())
		return;
	if (g->indexBuffer.length < 4 * 4)
		return;
	[g->encoder setRenderPipelineState:g->modVolFinalPipeline];
	[g->encoder setDepthStencilState:g->modVolStates[4]];
	[g->encoder setStencilReferenceValue:0x81];
	[g->encoder setCullMode:MTLCullModeNone];
	[g->encoder setFragmentBytes:&shadowAlpha length:sizeof(shadowAlpha) atIndex:3];
	g->statePipelineOk = false;
	g->draws++;
	[g->encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
						   indexCount:4
							indexType:MTLIndexTypeUInt32
						  indexBuffer:g->indexBuffer
					indexBufferOffset:0];
}

bool presentTexture(Handle handle, int viewX, int viewY, int viewWidth, int viewHeight,
		const float *quad, bool rotate, bool nearest, bool ignoreAlpha)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr)
		return false;
	id<MTLTexture> texture = handle != nullptr ? (__bridge id<MTLTexture>)handle : g->gameColor;
	if (texture == nil || viewWidth <= 0 || viewHeight <= 0)
		return false;
	// make sure the offscreen frame is submitted before the drawable's command buffer
	endGameFrame();
	id<MTLRenderCommandEncoder> encoder = ctx->beginRenderPass(MTLClearColorMake(0, 0, 0, 1));
	if (encoder == nil)
		return false;
	id<MTLRenderPipelineState> pipeline = getQuadPipeline(rotate, ignoreAlpha, ctx->getColorFormat());
	if (pipeline == nil)
		return false;
	[encoder setRenderPipelineState:pipeline];
	MTLViewport viewport = { (double)viewX, (double)viewY, (double)viewWidth, (double)viewHeight, 0.0, 1.0 };
	[encoder setViewport:viewport];
	int sx = viewX < 0 ? 0 : viewX;
	int sy = viewY < 0 ? 0 : viewY;
	int sw = viewWidth - (sx - viewX);
	int sh = viewHeight - (sy - viewY);
	if (sx + sw > ctx->getWidth()) sw = ctx->getWidth() - sx;
	if (sy + sh > ctx->getHeight()) sh = ctx->getHeight() - sy;
	if (sw <= 0 || sh <= 0)
		return false;
	[encoder setScissorRect:(MTLScissorRect){ (NSUInteger)sx, (NSUInteger)sy, (NSUInteger)sw, (NSUInteger)sh }];
	[encoder setCullMode:MTLCullModeNone];
	[encoder setVertexBytes:quad length:20 * sizeof(float) atIndex:0];
	SamplerDesc sd;
	sd.linear = !nearest;
	sd.clampU = sd.clampV = true;
	[encoder setFragmentTexture:texture atIndex:0];
	[encoder setFragmentSamplerState:getSampler(sd) atIndex:0];
	[encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	return true;
}

}	// namespace metal
