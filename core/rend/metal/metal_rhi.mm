/*
	Metal GPU layer of the native Metal renderer: MSL library, pipelines, textures, game render target
	and screen quad. The game logic lives in metal_renderer.cpp (plain C++, see metal_rhi.h).
	GPL-2.0-or-later, see metal_context.h
*/
#include "metal_rhi.h"
#include "metal_context.h"
#import <MetalFX/MetalFX.h>
#include "metal_shaders.h"
#include "log/Log.h"
#include "imgui.h"
#include "imgui_impl_metal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metal
{
namespace
{

struct State
{
	id<MTLLibrary> library = nil;
	MTLVertexDescriptor *vertexDescriptor = nil;
	MTLVertexDescriptor *vertexDescriptor1 = nil;	// two-volume polygons: second colours and uv
	MTLVertexDescriptor *n2Descriptor = nil;		// Naomi 2: with the normals
	MTLVertexDescriptor *n2Descriptor1 = nil;
	bool n2Supported = false;		// the Naomi 2 shaders compiled
	id<MTLBuffer> n2Lights = nil;	// the frame's light models
	NSUInteger n2LightsOffset = 0;
	NSUInteger n2LightsLength = 0;
	id<MTLRenderPipelineState> modVolPipelineN2 = nil;
	id<MTLRenderPipelineState> modVolPipelineOitN2 = nil;
	id<MTLRenderPipelineState> depthPassPipelineN2 = nil;
	// frame state, re-bound at the start of each render encoder
	VertexUniforms vtxUniforms{};
	FragmentUniforms fragUniforms{};
	id<MTLTexture> fogTexture = nil;
	id<MTLTexture> paletteTexture = nil;
	bool frameUniformsSet = false;
	// per-pixel mode
	bool oitActive = false;		// a per-pixel frame is being recorded
	bool oitLayout = false;		// the current encoder uses the per-pixel geometry layout (2 colour attachments)
	bool oitAttachmentless = false;
	id<MTLTexture> oitColor = nil;
	id<MTLTexture> oitDepth = nil;
	id<MTLBuffer> oitPixels = nil;
	id<MTLBuffer> oitPointers = nil;
	id<MTLBuffer> oitCounter = nil;
	id<MTLBuffer> oitTrParams = nil;
	uint32_t oitPixelCount = 0;
	int oitStride = 0;
	int oitMaxHeight = 0;
	bool oitPointersReset = false;
	int oitWidth = 0;
	int oitHeight = 0;
	int perPixelLayers = 32;
	int64_t oitPixelBufferBytes = 512ll * 1024 * 1024;
	id<MTLRenderPipelineState> trModVolPipelines[8] = {};	// [mode + 4 * naomi2]
	id<MTLRenderPipelineState> resolvePipelines[2] = {};
	id<MTLRenderPipelineState> modVolPipelineOit = nil;
	id<MTLDepthStencilState> disabledDepthState = nil;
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
	// per-pixel mode in tile memory (imageblocks): the whole frame is one render pass
	bool tileShaders = false;		// the tile memory shaders compiled
	bool tileOitSupported = false;	// ... and the device and pipelines allow it
	bool tileOit = false;			// the current per-pixel frame uses tile memory
	bool tileMergeEnabled = true;	// tile memory: merge the farthest layers when full
	// tile memory: layers merged / dropped because a pixel was full, counted by the GPU (one buffer per frame
	// in flight, read once the GPU is done with it)
	id<MTLBuffer> tileStatsBuf[4] = {};
	bool tileStatsUsed[4] = {};
	id<MTLBuffer> tileStatsCur = nil;
	int tileStatsClassic = 0;
	uint64_t tileMerged = 0, tileDropped = 0;
	int tileFrames = 0;
	bool tileLogged = false;
	bool tileSizeLogged = false;
	bool tileGuardChecked = false;	// the crash guard of the first tile memory pass of the session
	NSUInteger tileImageblockLength = 0;
	id<MTLRenderPipelineState> tileClearPipeline = nil;
	id<MTLRenderPipelineState> tileResolvePipelines[2] = {};
	id<MTLRenderPipelineState> tileTrModVolPipelines[8] = {};	// [mode + 4 * naomi2]
	id<MTLDepthStencilState> tileClearState = nil;		// clears the stencil
	std::mutex fixedMutex;				// fixed pipelines, built by the preload thread
	std::atomic<bool> fixedReady{false};
	bool fixedOk = false;
	// Metal 4 (iOS 26+, Apple A14 and newer): game rendering through MTL4 command buffers and argument tables
	bool useM4 = false;
	bool m4Present = false;	// the drawable is also rendered and presented on the Metal 4 queue
	id encoder4 = nil;	// id<MTL4RenderCommandEncoder>
	id screen4 = nil;	// id<MTL4RenderCommandEncoder> of the drawable
	bool screenRecording = false;	// the current Metal 4 command buffer holds the screen pass
	bool screenStarted = false;		// the drawable was cleared in this frame (a reopened pass loads it)
	id<MTLRenderPipelineState> imguiPipeline = nil;
	// MetalFX spatial upscaling of the game image (requestUpscale)
	id fxScaler = nil;				// id<MTLFXSpatialScaler>, or id<MTL4FXSpatialScaler> with Metal 4
	bool fxM4 = false;
	id<MTLTexture> fxOutput = nil;
	id<MTLFence> fxFence = nil;		// Metal 4: game frame -> MetalFX -> screen pass
	id<MTLBuffer> fxScratch = nil;	// Metal 4: target of the blit that waits for the game frame
	int fxInW = 0, fxInH = 0, fxOutW = 0, fxOutH = 0;
	bool fxFailed = false;			// no scaler for these sizes
	bool fxUnsupportedLogged = false;
	bool fxLargerLogged = false;
	int fxReqW = 0, fxReqH = 0;		// requested for the next screen pass
	bool fxReady = false;			// fxOutput holds the upscaled image of this screen pass
	struct M4
	{
		id queue = nil;				// id<MTL4CommandQueue>
		id commandBuffer = nil;		// id<MTL4CommandBuffer>, reused for every submission
		id allocators[4] = {};		// id<MTL4CommandAllocator>, one per submission in flight
		id vertexTable = nil;		// id<MTL4ArgumentTable>
		id fragmentTable = nil;
		id residency = nil;			// id<MTLResidencySet>: every resource the GPU uses must be in it
		id<MTLSharedEvent> event = nil;	// signalled with the serial of each finished submission
		uint64_t serial = 0;		// serial of the last submission
		bool recording = false;
		bool residencyDirty = false;
		id<MTLBuffer> ring[4] = {};	// per-submission upload memory (geometry, uniforms)
		size_t ringOffset = 0;
		int slot = 0;
		// Metal 4 command buffers don't keep resources alive: released objects wait here until the GPU is done
		struct Retired { id object; uint64_t serial; bool tracked; };
		std::vector<Retired> retired;
		// Pipeline compilation and cache
		id compiler = nil;			// id<MTL4Compiler>: what it builds is captured for the on-disk archive
		id plainCompiler = nil;		// id<MTL4Compiler> without capture, for the pipelines the archiver rejects
		id serializer = nil;		// id<MTL4PipelineDataSetSerializer>
		NSArray *archives = nil;	// NSArray<id<MTL4Archive>>: compiled pipelines of the previous sessions
		std::vector<NSURL *> archiveURLs;
		bool archiveDirty = false;
		bool archiveFailed = false;
		std::chrono::steady_clock::time_point lastSave = std::chrono::steady_clock::now();
	} m4;
	// Unspecialized pipelines (Metal 4): one per shader variant, specialized for each blend mode
	std::unordered_map<uint64_t, id<MTLRenderPipelineState>> unspecialized;
	// Texture heaps: game textures are sub-allocated from them
	std::vector<id<MTLHeap>> heaps;
	bool heapsUnsupported = false;
	std::atomic<bool> noSpecialization{false};	// fallbacks, should never be needed
	std::atomic<bool> m4CompilerFailed{false};
	NSUInteger vertexOffset = 0;
	NSUInteger indexOffset = 0;
	NSUInteger indexLength = 0;
	NSUInteger modVolOffset = 0;
	NSUInteger modVolLength = 0;
	NSUInteger trParamsOffset = 0;
	bool statePipelineOk = true;
	bool triangleList = false;
	std::unordered_map<uint64_t, id<MTLRenderPipelineState>> pipelines;
	std::mutex pipelineMutex;	// pipelines is also filled by the preload thread
	id<MTLBinaryArchive> archive = nil;
	NSURL *archiveURL = nil;
	NSURL *keysURL = nil;
	std::unordered_set<uint64_t> savedKeys;
	std::vector<uint64_t> newKeys;
	bool archiveDirty = false;
	dispatch_group_t preloadGroup = nil;
	std::atomic<bool> stopPreload{false};
	double compileMs = 0;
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
	// frame pacing: hitches (a frame that took more than 2.5 display refreshes) and the device's thermal state
	std::chrono::steady_clock::time_point lastFrameEnd;
	double maxFrameGapMs = 0;
	double prevFrameGapMs = 0;
	int hitches = 0;
	int thermalState = 0;	// NSProcessInfoThermalState
};

constexpr int kStatFrames = 120;

bool initModVols();

State *g = nullptr;

constexpr MTLPixelFormat kDepthStencilFormat = MTLPixelFormatDepth32Float_Stencil8;
// Metal 4 submissions in flight: a frame is two submissions (game, screen)
constexpr int kInFlight = 4;

// ---------------------------------------------------------------------------------------------
// Metal 4 backend. Used for the game rendering (game target, render to texture, per-pixel passes) when
// the device supports it. The drawable, the screen quad and ImGui stay on the classic queue
// (MetalContext); the two queues are synchronised with shared events.
// ---------------------------------------------------------------------------------------------
#define M4_API API_AVAILABLE(ios(26.0), macos(26.0), tvos(26.0))

M4_API static void m4Track(id resource)
{
	[(id<MTLResidencySet>)g->m4.residency addAllocation:(id<MTLAllocation>)resource];
	g->m4.residencyDirty = true;
}

// Makes a new resource accessible to the Metal 4 queue
static void track(id resource)
{
	if (g == nullptr || !g->useM4 || resource == nil)
		return;
	if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
		m4Track(resource);
}

// Releases an object once the GPU is done with it (immediately with classic Metal: its command buffers retain)
static void retire(id object, bool tracked = true)
{
	if (g == nullptr || !g->useM4 || object == nil)
		return;
	g->m4.retired.push_back({ object, g->m4.serial + 1, tracked });
}

M4_API static void m4Reclaim()
{
	auto& m = g->m4;
	const uint64_t done = m.event.signaledValue;
	size_t kept = 0;
	for (size_t i = 0; i < m.retired.size(); i++)
	{
		if (m.retired[i].serial <= done)
		{
			if (m.retired[i].tracked)
			{
				[(id<MTLResidencySet>)m.residency removeAllocation:(id<MTLAllocation>)m.retired[i].object];
				m.residencyDirty = true;
			}
			m.retired[i].object = nil;
		}
		else
			m.retired[kept++] = m.retired[i];
	}
	m.retired.resize(kept);
}

M4_API static void m4WaitFor(uint64_t serial)
{
	auto& m = g->m4;
	for (int i = 0; i < 100 && m.event.signaledValue < serial; i++)
		[m.event waitUntilSignaledValue:serial timeoutMS:20];
}

static_assert(sizeof(State::tileStatsBuf) / sizeof(State::tileStatsBuf[0]) == kInFlight, "one counter buffer per frame in flight");

static void tileHarvest(int i)
{
	if (!g->tileStatsUsed[i] || g->tileStatsBuf[i] == nil)
		return;
	uint32_t *p = (uint32_t *)g->tileStatsBuf[i].contents;
	g->tileMerged += p[0];
	g->tileDropped += p[1];
	p[0] = p[1] = 0;
	g->tileStatsUsed[i] = false;
}

M4_API static bool m4Begin()
{
	auto& m = g->m4;
	const uint64_t next = m.serial + 1;
	if (next > (uint64_t)kInFlight)
		m4WaitFor(next - kInFlight);	// the allocator and upload ring of that slot must be free
	m4Reclaim();
	m.slot = (int)(next % kInFlight);
	tileHarvest(m.slot);	// that slot's last frame is done
	[(id<MTL4CommandAllocator>)m.allocators[m.slot] reset];
	[(id<MTL4CommandBuffer>)m.commandBuffer beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)m.allocators[m.slot]];
	m.ringOffset = 0;
	m.recording = true;
	return true;
}

// Submits the recorded command buffer. drawable: the screen pass renders to it, present it afterwards.
M4_API static void m4Submit(id<CAMetalDrawable> drawable = nil, double minDuration = 0)
{
	auto& m = g->m4;
	if (!m.recording)
		return;
	id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)m.commandBuffer;
	[cb endCommandBuffer];
	if (m.residencyDirty)
	{
		[(id<MTLResidencySet>)m.residency commit];
		m.residencyDirty = false;
	}
	MetalContext *ctx = MetalContext::Instance();
	id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)m.queue;
	if (!g->m4Present)
	{
		// don't overwrite the game target while the classic queue is still presenting the previous frame
		[queue waitForEvent:ctx->getPresentEvent() value:ctx->getPresentValue()];
	}
	if (drawable != nil)
		[queue waitForDrawable:drawable];	// the display may still be scanning it out
	// GPU time of the game work, for the performance log (the screen pass isn't counted, as with classic Metal)
	MTL4CommitOptions *options = [MTL4CommitOptions new];
	if (drawable == nil)
	{
		State *state = g;
		[options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
			if (g != state || feedback.error != nil)
				return;
			const double ms = (feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0;
			double expected = state->gpuMs.load();
			while (!state->gpuMs.compare_exchange_weak(expected, expected + ms)) {}
			state->gpuFrames++;
		}];
	}
	[queue commit:&cb count:1 options:options];
	m.serial++;
	[queue signalEvent:m.event value:m.serial];
	if (drawable != nil)
	{
		[queue signalDrawable:drawable];
		if (minDuration > 0)
			[drawable presentAfterMinimumDuration:minDuration];
		else
			[drawable present];
	}
	else if (!g->m4Present)
	{
		// the next classic presentation waits for this submission
		ctx->setGameFrameSync(m.event, m.serial);
	}
	m.recording = false;
}

// Upload memory of the current submission
static void *ringAlloc(size_t size, __strong id<MTLBuffer>& buffer, NSUInteger& offset)
{
	auto& m = g->m4;
	NSUInteger aligned = (m.ringOffset + 255) & ~(NSUInteger)255;
	id<MTLBuffer> ring = m.ring[m.slot];
	if (ring == nil || aligned + size > ring.length)
	{
		const NSUInteger newSize = std::max<NSUInteger>(ring != nil ? ring.length * 2 : 8 * 1024 * 1024, size + 256);
		if (ring != nil)
			retire(ring);
		ring = [MetalContext::Instance()->getDevice() newBufferWithLength:newSize
				options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
		if (ring == nil)
			return nullptr;
		track(ring);
		m.ring[m.slot] = ring;
		aligned = 0;
	}
	buffer = ring;
	offset = aligned;
	m.ringOffset = aligned + size;
	return (uint8_t *)ring.contents + aligned;
}

M4_API static MTL4RenderPassDescriptor *m4PassDescriptor(MTLRenderPassDescriptor *rp)
{
	MTL4RenderPassDescriptor *d = [MTL4RenderPassDescriptor new];
	for (int i = 0; i < 2; i++)
		if (rp.colorAttachments[i].texture != nil)
			d.colorAttachments[i] = rp.colorAttachments[i];
	if (rp.depthAttachment.texture != nil)
		d.depthAttachment = rp.depthAttachment;
	if (rp.stencilAttachment.texture != nil)
		d.stencilAttachment = rp.stencilAttachment;
	d.imageblockSampleLength = rp.imageblockSampleLength;
	d.tileWidth = rp.tileWidth;
	d.tileHeight = rp.tileHeight;
	if (rp.renderTargetWidth != 0)
	{
		d.renderTargetWidth = rp.renderTargetWidth;
		d.renderTargetHeight = rp.renderTargetHeight;
		d.defaultRasterSampleCount = rp.defaultRasterSampleCount;
	}
	return d;
}

// (a macro: the MTLStages type only exists on iOS 26)
#define kAllGraphicsStages (MTLStageVertex | MTLStageFragment | MTLStageBlit)

// Only one encoder can be open: work encoded in the middle of the screen pass closes it (it's reopened with a load)
M4_API static void m4EndScreenEncoder()
{
	if (g->screen4 != nil)
	{
		[(id<MTL4RenderCommandEncoder>)g->screen4 endEncoding];
		g->screen4 = nil;
	}
}

M4_API static bool m4StartRenderEncoder(MTLRenderPassDescriptor *rp)
{
	m4EndScreenEncoder();
	id<MTL4RenderCommandEncoder> enc = [(id<MTL4CommandBuffer>)g->m4.commandBuffer renderCommandEncoderWithDescriptor:m4PassDescriptor(rp)];
	if (enc == nil)
		return false;
	// Metal 4 doesn't track hazards: wait for everything earlier on the queue (render targets, lists, copies)
	[enc barrierAfterQueueStages:kAllGraphicsStages beforeStages:(MTLStageVertex | MTLStageFragment)
			visibilityOptions:MTL4VisibilityOptionDevice];
	[enc setArgumentTable:(id<MTL4ArgumentTable>)g->m4.vertexTable atStages:MTLRenderStageVertex];
	[enc setArgumentTable:(id<MTL4ArgumentTable>)g->m4.fragmentTable atStages:MTLRenderStageFragment];
	g->encoder4 = enc;
	return true;
}

M4_API static id<MTL4ComputeCommandEncoder> m4StartCopyEncoder()
{
	m4EndScreenEncoder();
	id<MTL4ComputeCommandEncoder> enc = [(id<MTL4CommandBuffer>)g->m4.commandBuffer computeCommandEncoder];
	[enc barrierAfterQueueStages:kAllGraphicsStages beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
	return enc;
}

#define E4 ((id<MTL4RenderCommandEncoder>)g->encoder4)
#define VT4 ((id<MTL4ArgumentTable>)g->m4.vertexTable)
#define FT4 ((id<MTL4ArgumentTable>)g->m4.fragmentTable)

M4_API static void m4SetBytes(id<MTL4ArgumentTable> table, const void *data, size_t length, NSUInteger index)
{
	id<MTLBuffer> buffer = nil;
	NSUInteger offset = 0;
	void *dst = ringAlloc(length, buffer, offset);
	if (dst == nullptr)
		return;
	memcpy(dst, data, length);
	[table setAddress:buffer.gpuAddress + offset atIndex:index];
}

// ---- encoder wrapper: same calls for classic Metal and Metal 4 ----
#define IF_M4(m4code, classic) \
	do { if (g->useM4) { if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *)) { m4code; } } else { classic; } } while (0)

static bool encActive() {
	return g != nullptr && (g->encoder != nil || g->encoder4 != nil);
}
static void enc_setPipeline(id<MTLRenderPipelineState> p) {
	IF_M4([E4 setRenderPipelineState:p], [g->encoder setRenderPipelineState:p]);
}
static void enc_setDepthStencil(id<MTLDepthStencilState> st) {
	IF_M4([E4 setDepthStencilState:st], [g->encoder setDepthStencilState:st]);
}
static void enc_setStencilRef(uint32_t v) {
	IF_M4([E4 setStencilReferenceValue:v], [g->encoder setStencilReferenceValue:v]);
}
static void enc_setCull(MTLCullMode m) {
	IF_M4([E4 setCullMode:m], [g->encoder setCullMode:m]);
}
static void enc_setViewport(MTLViewport v) {
	IF_M4([E4 setViewport:v], [g->encoder setViewport:v]);
}
static void enc_setScissor(MTLScissorRect r) {
	IF_M4([E4 setScissorRect:r], [g->encoder setScissorRect:r]);
}
static void enc_setWinding(MTLWinding w) {
	IF_M4([E4 setFrontFacingWinding:w], [g->encoder setFrontFacingWinding:w]);
}
static void enc_setVertexBuffer(id<MTLBuffer> b, NSUInteger offset, NSUInteger index) {
	IF_M4([VT4 setAddress:b.gpuAddress + offset atIndex:index], [g->encoder setVertexBuffer:b offset:offset atIndex:index]);
}
static void enc_setVertexBytes(const void *data, size_t length, NSUInteger index) {
	IF_M4(m4SetBytes(VT4, data, length, index), [g->encoder setVertexBytes:data length:length atIndex:index]);
}
static void enc_setFragmentBytes(const void *data, size_t length, NSUInteger index) {
	IF_M4(m4SetBytes(FT4, data, length, index), [g->encoder setFragmentBytes:data length:length atIndex:index]);
}
static void enc_setFragmentBuffer(id<MTLBuffer> b, NSUInteger offset, NSUInteger index) {
	IF_M4([FT4 setAddress:b.gpuAddress + offset atIndex:index], [g->encoder setFragmentBuffer:b offset:offset atIndex:index]);
}
static void enc_setFragmentTexture(id<MTLTexture> t, NSUInteger index) {
	IF_M4([FT4 setTexture:t.gpuResourceID atIndex:index], [g->encoder setFragmentTexture:t atIndex:index]);
}
static void enc_setFragmentSampler(id<MTLSamplerState> s, NSUInteger index) {
	IF_M4([FT4 setSamplerState:s.gpuResourceID atIndex:index], [g->encoder setFragmentSamplerState:s atIndex:index]);
}
static void enc_drawIndexed(MTLPrimitiveType type, NSUInteger count, id<MTLBuffer> indexBuffer, NSUInteger byteOffset) {
	IF_M4([E4 drawIndexedPrimitives:type indexCount:count indexType:MTLIndexTypeUInt32
			indexBuffer:indexBuffer.gpuAddress + byteOffset indexBufferLength:count * 4],
		[g->encoder drawIndexedPrimitives:type indexCount:count indexType:MTLIndexTypeUInt32
			indexBuffer:indexBuffer indexBufferOffset:byteOffset]);
}
static void enc_draw(MTLPrimitiveType type, NSUInteger start, NSUInteger count) {
	IF_M4([E4 drawPrimitives:type vertexStart:start vertexCount:count],
		[g->encoder drawPrimitives:type vertexStart:start vertexCount:count]);
}
static void enc_end()
{
	if (g->encoder4 != nil) {
		IF_M4([E4 endEncoding], (void)0);
		g->encoder4 = nil;
	}
	if (g->encoder != nil) {
		[g->encoder endEncoding];
		g->encoder = nil;
	}
}

// Starts a render encoder on the current command buffer
static bool startRenderEncoder(MTLRenderPassDescriptor *rp)
{
	if (encActive())
		enc_end();
	if (g->useM4)
	{
		bool ok = false;
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			ok = m4StartRenderEncoder(rp);
		return ok;
	}
	g->encoder = [g->commandBuffer renderCommandEncoderWithDescriptor:rp];
	return g->encoder != nil;
}

static bool commandBufferActive() {
	return g->useM4 ? g->m4.recording : g->commandBuffer != nil;
}

// Starts recording a command buffer for game rendering
static bool beginCommandBuffer()
{
	if (g->useM4)
	{
		if (g->m4.recording)
			return true;	// the screen pass is being recorded: continue in the same command buffer
		bool ok = false;
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			ok = m4Begin();
		return ok;
	}
	g->commandBuffer = [MetalContext::Instance()->getQueue() commandBuffer];
	return g->commandBuffer != nil;
}

// ---- copy operations on the current command buffer (no render encoder may be open) ----
static void encodeFillBuffer(id<MTLBuffer> buffer, NSRange range, uint8_t value)
{
	if (encActive())
		enc_end();
	if (g->useM4) {
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *)) {
			id<MTL4ComputeCommandEncoder> enc = m4StartCopyEncoder();
			[enc fillBuffer:buffer range:range value:value];
			[enc endEncoding];
		}
		return;
	}
	id<MTLBlitCommandEncoder> blit = [g->commandBuffer blitCommandEncoder];
	[blit fillBuffer:buffer range:range value:value];
	[blit endEncoding];
}

static void encodeGenerateMipmaps(const std::vector<id<MTLTexture>>& textures)
{
	if (encActive())
		enc_end();
	if (g->useM4) {
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *)) {
			id<MTL4ComputeCommandEncoder> enc = m4StartCopyEncoder();
			for (id<MTLTexture> texture : textures)
				[enc generateMipmapsForTexture:texture];
			[enc endEncoding];
		}
		return;
	}
	id<MTLBlitCommandEncoder> blit = [g->commandBuffer blitCommandEncoder];
	for (id<MTLTexture> texture : textures)
		[blit generateMipmapsForTexture:texture];
	[blit endEncoding];
}

static void encodeTextureToBuffer(id<MTLTexture> texture, int width, int height, id<MTLBuffer> buffer)
{
	if (encActive())
		enc_end();
	const NSUInteger bytesPerRow = (NSUInteger)width * 4;
	if (g->useM4) {
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *)) {
			id<MTL4ComputeCommandEncoder> enc = m4StartCopyEncoder();
			[enc copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
					  sourceSize:MTLSizeMake(width, height, 1) toBuffer:buffer destinationOffset:0
		  destinationBytesPerRow:bytesPerRow destinationBytesPerImage:bytesPerRow * height];
			[enc endEncoding];
		}
		return;
	}
	id<MTLBlitCommandEncoder> blit = [g->commandBuffer blitCommandEncoder];
	[blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
			   sourceSize:MTLSizeMake(width, height, 1) toBuffer:buffer destinationOffset:0
	  destinationBytesPerRow:bytesPerRow destinationBytesPerImage:bytesPerRow * height];
	[blit endEncoding];
}

M4_API static bool m4Init(id<MTLDevice> device)
{
	auto& m = g->m4;
	if (![device supportsFamily:MTLGPUFamilyMetal4])
		return false;
	m.queue = [device newMTL4CommandQueue];
	m.commandBuffer = [device newCommandBuffer];
	for (int i = 0; i < kInFlight; i++)
		m.allocators[i] = [device newCommandAllocator];
	NSError *error = nil;
	MTL4ArgumentTableDescriptor *vd = [MTL4ArgumentTableDescriptor new];
	vd.maxBufferBindCount = 6;	// geometry, uniforms, volumes, polygon number, Naomi 2 polygon, Naomi 2 lights
	vd.initializeBindings = YES;
	m.vertexTable = [device newArgumentTableWithDescriptor:vd error:&error];
	MTL4ArgumentTableDescriptor *fd = [MTL4ArgumentTableDescriptor new];
	fd.maxBufferBindCount = 9;
	fd.maxTextureBindCount = 4;
	fd.maxSamplerStateBindCount = 3;
	fd.initializeBindings = YES;
	m.fragmentTable = [device newArgumentTableWithDescriptor:fd error:&error];
	MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
	rd.label = @"flycast";
	m.residency = [device newResidencySetWithDescriptor:rd error:&error];
	m.event = [device newSharedEvent];
	if (m.queue == nil || m.commandBuffer == nil || m.vertexTable == nil || m.fragmentTable == nil || m.residency == nil || m.event == nil)
	{
		WARN_LOG(RENDERER, "Metal: Metal 4 setup failed, using classic Metal: %s", error != nil ? [[error localizedDescription] UTF8String] : "?");
		return false;
	}
	for (int i = 0; i < kInFlight; i++)
		if (m.allocators[i] == nil)
			return false;
	// Pipeline compilers. The serializer captures the compiled pipelines for the on-disk archive.
	MTL4PipelineDataSetSerializerDescriptor *sd = [MTL4PipelineDataSetSerializerDescriptor new];
	sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
	m.serializer = [device newPipelineDataSetSerializerWithDescriptor:sd];
	MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
	cd.label = @"flycast";
	cd.pipelineDataSetSerializer = (id<MTL4PipelineDataSetSerializer>)m.serializer;
	m.compiler = [device newCompilerWithDescriptor:cd error:&error];
	MTL4CompilerDescriptor *pd = [MTL4CompilerDescriptor new];
	pd.label = @"flycast (not archived)";
	m.plainCompiler = [device newCompilerWithDescriptor:pd error:&error];
	if (m.compiler == nil || m.plainCompiler == nil)
	{
		WARN_LOG(RENDERER, "Metal: Metal 4 compiler unavailable, using classic Metal: %s", error != nil ? [[error localizedDescription] UTF8String] : "?");
		return false;
	}
	id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)m.queue;
	[queue addResidencySet:(id<MTLResidencySet>)m.residency];
	// The screen too is rendered on this queue when the layer's drawables are available to it
	id<MTLResidencySet> drawables = MetalContext::Instance()->getLayerResidencySet();
	if (drawables != nil)
	{
		[queue addResidencySet:drawables];
		g->m4Present = true;
	}
	return true;
}

M4_API static void m4Term()
{
	auto& m = g->m4;
	m4EndScreenEncoder();
	if (m.recording)
		m4Submit();
	g->screenRecording = false;
	m4WaitFor(m.serial);
	m.retired.clear();
}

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

uint64_t pipelineKey(const DrawState& s)
{
	uint64_t k = 0;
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
	k |= (uint64_t)((s.oitPass + 1) & 3) << 23;
	k |= (uint64_t)s.shadowed << 25;
	k |= (uint64_t)s.area1 << 26;
	k |= (uint64_t)s.naomi2 << 28;
	k |= (uint64_t)(s.oitPass == 2 && s.tileOit) << 29;
	k |= (uint64_t)(s.oitPass == 2 && s.tileOit && s.tileMerge) << 30;
	return k;
}

DrawState stateFromKey(uint64_t k)
{
	DrawState s;
	s.gouraud = (k >> 0) & 1;
	s.alphaTest = (k >> 1) & 1;
	s.insideClip = (k >> 2) & 1;
	s.useAlpha = (k >> 3) & 1;
	s.texture = (k >> 4) & 1;
	s.ignoreTexAlpha = (k >> 5) & 1;
	s.offset = (k >> 6) & 1;
	s.bumpmap = (k >> 7) & 1;
	s.clamping = (k >> 8) & 1;
	s.trilinear = (k >> 9) & 1;
	s.dithering = (k >> 10) & 1;
	s.shaderInstr = (k >> 11) & 3;
	s.fog = (k >> 13) & 3;
	s.palette = (k >> 15) & 3;
	s.srcBlend = (k >> 17) & 7;
	s.dstBlend = (k >> 20) & 7;
	s.oitPass = (int)((k >> 23) & 3) - 1;
	s.shadowed = (k >> 25) & 1;
	s.area1 = (k >> 26) & 1;
	s.naomi2 = (k >> 28) & 1;
	s.tileOit = (k >> 29) & 1;
	s.tileMerge = (k >> 30) & 1;
	return s;
}

static MTLFunctionConstantValues *constantValues(const DrawState& s)
{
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
	setBool(cv, s.shadowed, 14);
	// Naomi 2: no lighting for the per-pixel depth pass (as with Vulkan), second volume of two-volume polygons
	setBool(cv, s.naomi2 && s.oitPass != 0, 16);
	setBool(cv, s.area1, 17);
	setBool(cv, s.oitPass == 2 && s.tileOit && s.tileMerge, 18);
	return cv;
}

static NSString *vertexFunctionName(const DrawState& s) {
	if (s.naomi2)
		return s.oitPass == 2 ? @"n2OitVertex" : @"n2Vertex";
	return s.oitPass == 2 ? @"oitVertex" : @"mainVertex";
}

static MTLVertexDescriptor *vertexDescriptorFor(const DrawState& s) {
	if (s.naomi2)
		return s.area1 ? g->n2Descriptor1 : g->n2Descriptor;
	return s.area1 ? g->vertexDescriptor1 : g->vertexDescriptor;
}
static NSString *fragmentFunctionName(const DrawState& s) {
	if (s.oitPass == 0 && !s.alphaTest)
		return @"oitDepthFragment";
	if (s.oitPass == 2 && s.tileOit)
		return @"oitTileAppendFragment";
	return s.oitPass < 0 ? @"mainFragment" : s.oitPass == 2 ? @"oitAppendFragment" : @"oitOpaqueFragment";
}

MTLRenderPipelineDescriptor *makePipelineDescriptor(const DrawState& s, NSError **error)
{
	MTLFunctionConstantValues *cv = constantValues(s);
	id<MTLFunction> vs = [g->library newFunctionWithName:vertexFunctionName(s) constantValues:cv error:error];
	if (vs == nil)
		return nil;
	id<MTLFunction> fs = [g->library newFunctionWithName:fragmentFunctionName(s) constantValues:cv error:error];
	if (fs == nil)
		return nil;
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = vs;
	d.fragmentFunction = fs;
	d.vertexDescriptor = vertexDescriptorFor(s);
	if (s.oitPass == 2 && !s.tileOit)
	{
		// attachment-less pass: the fragments only go to the per-pixel lists
		d.rasterSampleCount = 1;
	}
	else if (s.oitPass == 2)
	{
		// tile memory: the frame's render pass, the fragments go to the imageblock
		d.depthAttachmentPixelFormat = kDepthStencilFormat;
		d.stencilAttachmentPixelFormat = kDepthStencilFormat;
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		d.colorAttachments[0].blendingEnabled = NO;
		d.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
	}
	else
	{
		d.depthAttachmentPixelFormat = kDepthStencilFormat;
		d.stencilAttachmentPixelFormat = kDepthStencilFormat;
		MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
		ca.pixelFormat = MTLPixelFormatRGBA8Unorm;
		if (s.oitPass == 0)
		{
			ca.blendingEnabled = NO;
			ca.writeMask = MTLColorWriteMaskNone;
		}
		else
		{
			ca.blendingEnabled = YES;
			ca.sourceRGBBlendFactor = blendFactor(s.srcBlend, true);
			ca.destinationRGBBlendFactor = blendFactor(s.dstBlend, false);
			ca.rgbBlendOperation = MTLBlendOperationAdd;
			ca.sourceAlphaBlendFactor = blendFactor(s.srcBlend, true);
			ca.destinationAlphaBlendFactor = blendFactor(s.dstBlend, false);
			ca.alphaBlendOperation = MTLBlendOperationAdd;
			ca.writeMask = MTLColorWriteMaskAll;
		}
	}
	if (g->archive != nil)
		d.binaryArchives = @[ g->archive ];
	return d;
}

// ---- Metal 4 pipelines ----
// Built by the Metal 4 compiler. The blend state is left unspecialized: the shaders of a variant are compiled
// once, and the pipeline is then specialized (no shader compilation) for each pair of blend factors.

M4_API static MTL4FunctionDescriptor *m4Function(NSString *name, MTLFunctionConstantValues *cv)
{
	MTL4LibraryFunctionDescriptor *f = [MTL4LibraryFunctionDescriptor new];
	f.name = name;
	f.library = g->library;
	MTL4SpecializedFunctionDescriptor *sf = [MTL4SpecializedFunctionDescriptor new];
	sf.functionDescriptor = f;
	sf.constantValues = cv;
	return sf;
}

M4_API static MTL4CompilerTaskOptions *m4CompileOptions()
{
	if (g->m4.archives.count == 0)
		return nil;
	MTL4CompilerTaskOptions *options = [MTL4CompilerTaskOptions new];
	options.lookupArchives = g->m4.archives;
	return options;
}

M4_API static id<MTLRenderPipelineState> m4CreatePipeline(const DrawState& s, NSError **error)
{
	MTLFunctionConstantValues *cv = constantValues(s);
	MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
	d.vertexFunctionDescriptor = m4Function(vertexFunctionName(s), cv);
	d.fragmentFunctionDescriptor = m4Function(fragmentFunctionName(s), cv);
	d.vertexDescriptor = vertexDescriptorFor(s);
	d.rasterSampleCount = 1;
	id<MTL4Compiler> compiler = (id<MTL4Compiler>)g->m4.compiler;
	// The per-pixel depth and append pipelines write no colour, and the archiver rejects them: not archived
	id<MTL4Compiler> plainCompiler = (id<MTL4Compiler>)g->m4.plainCompiler;
	if (s.oitPass == 2)
	{
		if (s.tileOit)
		{
			// tile memory: the frame's render pass, the fragments go to the imageblock
			d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
			d.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
			d.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
		}
		return [plainCompiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:m4CompileOptions() error:error];
	}

	MTL4RenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
	ca.pixelFormat = MTLPixelFormatRGBA8Unorm;
	if (s.oitPass == 0)
	{
		ca.blendingState = MTL4BlendStateDisabled;
		ca.writeMask = MTLColorWriteMaskNone;
		return [plainCompiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:m4CompileOptions() error:error];
	}

	DrawState base = s;
	base.srcBlend = base.dstBlend = 0;
	const uint64_t baseKey = pipelineKey(base);
	id<MTLRenderPipelineState> unspecialized = nil;
	if (!g->noSpecialization)
	{
		{
			std::lock_guard<std::mutex> lock(g->pipelineMutex);
			auto it = g->unspecialized.find(baseKey);
			if (it != g->unspecialized.end())
				unspecialized = it->second;
		}
		if (unspecialized == nil)
		{
			ca.blendingState = MTL4BlendStateUnspecialized;
			ca.sourceRGBBlendFactor = MTLBlendFactorUnspecialized;
			ca.destinationRGBBlendFactor = MTLBlendFactorUnspecialized;
			ca.rgbBlendOperation = MTLBlendOperationUnspecialized;
			ca.sourceAlphaBlendFactor = MTLBlendFactorUnspecialized;
			ca.destinationAlphaBlendFactor = MTLBlendFactorUnspecialized;
			ca.alphaBlendOperation = MTLBlendOperationUnspecialized;
			ca.writeMask = MTLColorWriteMaskUnspecialized;
			unspecialized = [compiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:m4CompileOptions() error:error];
			if (unspecialized != nil)
			{
				std::lock_guard<std::mutex> lock(g->pipelineMutex);
				g->unspecialized.emplace(baseKey, unspecialized);
			}
		}
	}
	ca.blendingState = MTL4BlendStateEnabled;
	ca.sourceRGBBlendFactor = blendFactor(s.srcBlend, true);
	ca.destinationRGBBlendFactor = blendFactor(s.dstBlend, false);
	ca.rgbBlendOperation = MTLBlendOperationAdd;
	ca.sourceAlphaBlendFactor = blendFactor(s.srcBlend, true);
	ca.destinationAlphaBlendFactor = blendFactor(s.dstBlend, false);
	ca.alphaBlendOperation = MTLBlendOperationAdd;
	ca.writeMask = MTLColorWriteMaskAll;
	if (unspecialized != nil)
	{
		id<MTLRenderPipelineState> pipeline = [compiler newRenderPipelineStateBySpecializationWithDescriptor:d pipeline:unspecialized error:error];
		if (pipeline != nil)
			return pipeline;
	}
	if (!g->noSpecialization)
	{
		// Shouldn't happen: compile every blend mode separately from now on
		WARN_LOG(RENDERER, "Metal: pipeline specialization failed, compiling each blend mode: %s",
				error != nullptr && *error != nil ? [[*error localizedDescription] UTF8String] : "?");
		g->noSpecialization = true;
	}
	return [compiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:m4CompileOptions() error:error];
}

// Creates the pipeline of a draw state. Classic Metal also returns its descriptor, for the binary archive.
static id<MTLRenderPipelineState> createPipeline(const DrawState& s, NSError **error, MTLRenderPipelineDescriptor **classicDescriptor)
{
	if (classicDescriptor != nullptr)
		*classicDescriptor = nil;
	if (g->useM4)
	{
		id<MTLRenderPipelineState> pipeline = nil;
		if (!g->m4CompilerFailed)
		{
			if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
				pipeline = m4CreatePipeline(s, error);
			if (pipeline != nil)
				return pipeline;
			// Shouldn't happen: fall back to the classic compiler (its pipelines work with Metal 4 encoders too)
			WARN_LOG(RENDERER, "Metal: Metal 4 pipeline compilation failed, using the classic compiler: %s",
					error != nullptr && *error != nil ? [[*error localizedDescription] UTF8String] : "?");
			g->m4CompilerFailed = true;
		}
		MTLRenderPipelineDescriptor *d = makePipelineDescriptor(s, error);
		return d != nil ? [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:error] : nil;
	}
	MTLRenderPipelineDescriptor *d = makePipelineDescriptor(s, error);
	if (d == nil)
		return nil;
	if (classicDescriptor != nullptr)
		*classicDescriptor = d;
	return [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:error];
}

// ---- Pipeline cache ----
// Every pipeline variant a game needed is remembered (its key) and its compiled GPU code is kept on disk:
// in a Metal binary archive with classic Metal, in Metal 4 archives otherwise. At startup the known variants
// are re-created in the background from the archives, so the first time an effect shows up in a session no
// longer stalls the frame.

static NSString *cachePrefix()
{
	// The file names depend on the shader source so that a new build doesn't reuse stale code
	const std::string source = std::string(kMetalShaderSource) + kMetalN2ShaderSource + kMetalTileOitShaderSource;
	const size_t hash = std::hash<std::string>()(source) ^ ((size_t)g->perPixelLayers << 1);
	return [NSString stringWithFormat:@"flycast-metal-%016zx.", hash];
}

static NSURL *cacheDirectory() {
	return [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject;
}

static NSURL *cacheFileURL(NSString *suffix)
{
	NSURL *dir = cacheDirectory();
	if (dir == nil)
		return nil;
	return [dir URLByAppendingPathComponent:[cachePrefix() stringByAppendingString:suffix]];
}

// Deletes the cache files of other builds
static void removeStaleCacheFiles()
{
	NSURL *dir = cacheDirectory();
	if (dir == nil)
		return;
	NSFileManager *fm = [NSFileManager defaultManager];
	NSString *current = cachePrefix();
	for (NSString *name in [fm contentsOfDirectoryAtPath:dir.path error:nil])
		if ([name hasPrefix:@"flycast-metal-"] && ![name hasPrefix:current])
			[fm removeItemAtURL:[dir URLByAppendingPathComponent:name] error:nil];
}

constexpr int kMaxM4Archives = 16;

static NSURL *m4ArchiveURL(int index) {
	return cacheFileURL([NSString stringWithFormat:@"m4archive%d", index]);
}

M4_API static void m4OpenArchives()
{
	id<MTLDevice> device = MetalContext::Instance()->getDevice();
	NSMutableArray *archives = [NSMutableArray array];
	g->m4.archiveURLs.clear();
	for (int i = 0; i < kMaxM4Archives; i++)
	{
		NSURL *url = m4ArchiveURL(i);
		if (url == nil || ![[NSFileManager defaultManager] fileExistsAtPath:url.path])
			continue;
		NSError *error = nil;
		id<MTL4Archive> archive = [device newArchiveWithURL:url error:&error];
		if (archive == nil)
		{
			WARN_LOG(RENDERER, "Metal: pipeline archive %d unreadable, deleting it: %s", i, error != nil ? [[error localizedDescription] UTF8String] : "?");
			[[NSFileManager defaultManager] removeItemAtURL:url error:nil];
			continue;
		}
		[archives addObject:archive];
		g->m4.archiveURLs.push_back(url);
	}
	g->m4.archives = archives;
}

// Saves what the Metal 4 compiler built since the last save, as a new archive (every archive is searched at
// startup). An archive only holds the pipelines compiled in its session, not the ones found in older archives,
// so archives can't be merged: when all the slots are used, the oldest one is replaced (its pipelines are
// compiled again the next time they're needed, and saved again).
// final: the session ends. Otherwise only saved every 10 minutes: each save is a new archive file.
M4_API static void m4SaveArchive(bool final)
{
	auto& m = g->m4;
	if (!m.archiveDirty || m.archiveFailed)
		return;
	const auto now = std::chrono::steady_clock::now();
	if (!final && now - m.lastSave < std::chrono::minutes(10))
		return;
	m.lastSave = now;
	// Wait for the preload, which compiles what the archives don't have
	if (g->preloadGroup != nil && dispatch_group_wait(g->preloadGroup, DISPATCH_TIME_NOW) != 0)
		return;
	NSFileManager *fm = [NSFileManager defaultManager];
	int index = -1;
	for (int i = 0; i < kMaxM4Archives && index < 0; i++)
		if (std::find_if(m.archiveURLs.begin(), m.archiveURLs.end(), [&](NSURL *u) { return [u isEqual:m4ArchiveURL(i)]; })
				== m.archiveURLs.end())
			index = i;
	if (index < 0)
	{
		// all slots used: replace the oldest archive
		NSDate *oldest = nil;
		size_t oldestPos = 0;
		for (size_t i = 0; i < m.archiveURLs.size(); i++)
		{
			NSDate *date = [fm attributesOfItemAtPath:m.archiveURLs[i].path error:nil].fileModificationDate;
			if (oldest == nil || (date != nil && [date compare:oldest] == NSOrderedAscending))
			{
				oldest = date;
				oldestPos = i;
			}
		}
		for (int i = 0; i < kMaxM4Archives; i++)
			if ([m4ArchiveURL(i) isEqual:m.archiveURLs[oldestPos]])
				index = i;
		m.archiveURLs.erase(m.archiveURLs.begin() + oldestPos);
		if (index < 0)
			return;
	}
	NSURL *url = m4ArchiveURL(index);
	if (url == nil)
		return;
	[fm removeItemAtURL:url error:nil];
	NSError *error = nil;
	if (![(id<MTL4PipelineDataSetSerializer>)m.serializer serializeAsArchiveAndFlushToURL:url error:&error])
	{
		m.archiveDirty = false;
		// The new variants were only blend modes of shaders already saved (specializations aren't archived:
		// they cost no compilation), or pipelines that aren't archived
		if (error != nil && [error.localizedDescription containsString:@"Nothing to serialize"])
		{
			DEBUG_LOG(RENDERER, "Metal: no newly compiled pipelines to save");
			return;
		}
		WARN_LOG(RENDERER, "Metal: can't save the compiled pipelines, keeping only the variant list: %s",
				error != nil ? [[error localizedDescription] UTF8String] : "?");
		m.archiveFailed = true;
		return;
	}
	m.archiveDirty = false;
	m.archiveURLs.push_back(url);
	DEBUG_LOG(RENDERER, "Metal: compiled pipelines saved (%d archives)", (int)m.archiveURLs.size());
}

static void openPipelineCache()
{
	removeStaleCacheFiles();
	g->archiveURL = cacheFileURL(@"binarchive");
	g->keysURL = cacheFileURL(@"keys");
	if (g->archiveURL == nil || g->keysURL == nil)
		return;
	// The variant list is shared by both paths
	NSData *data = [NSData dataWithContentsOfURL:g->keysURL];
	if (data != nil)
	{
		const uint64_t *keys = (const uint64_t *)data.bytes;
		const size_t count = data.length / sizeof(uint64_t);
		g->savedKeys.insert(keys, keys + count);
	}
	if (g->useM4)
	{
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			m4OpenArchives();
		return;
	}
	id<MTLDevice> device = MetalContext::Instance()->getDevice();
	MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
	NSError *error = nil;
	if ([[NSFileManager defaultManager] fileExistsAtPath:g->archiveURL.path])
	{
		ad.url = g->archiveURL;
		g->archive = [device newBinaryArchiveWithDescriptor:ad error:&error];
		if (g->archive == nil)
			WARN_LOG(RENDERER, "Metal: pipeline cache unreadable, starting a new one: %s",
					error != nil ? [[error localizedDescription] UTF8String] : "?");
	}
	if (g->archive == nil)
	{
		ad.url = nil;
		g->archive = [device newBinaryArchiveWithDescriptor:ad error:&error];
	}
}

// Re-creates the known pipelines on a background queue
static void preloadPipelines()
{
	std::vector<uint64_t> keys(g->savedKeys.begin(), g->savedKeys.end());
	State *state = g;
	const int archives = g->useM4 ? (int)g->m4.archiveURLs.size() : (g->archive != nil ? 1 : 0);
	state->preloadGroup = dispatch_group_create();
	dispatch_group_async(state->preloadGroup, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		@autoreleasepool {
			initModVols();
		}
		if (keys.empty())
			return;
		const auto start = std::chrono::steady_clock::now();
		int created = 0;
		for (uint64_t key : keys)
		{
			if (state->stopPreload)
				break;
			if ((stateFromKey(key).naomi2 && !state->n2Supported) || (stateFromKey(key).tileOit && !state->tileShaders))
				continue;
			{
				std::lock_guard<std::mutex> lock(state->pipelineMutex);
				if (state->pipelines.count(key) != 0)
					continue;
			}
			@autoreleasepool {
				NSError *error = nil;
				id<MTLRenderPipelineState> pipeline = createPipeline(stateFromKey(key), &error, nullptr);
				if (pipeline != nil)
				{
					std::lock_guard<std::mutex> lock(state->pipelineMutex);
					if (state->pipelines.count(key) == 0)
						state->pipelines[key] = pipeline;
					created++;
				}
			}
		}
		NOTICE_LOG(RENDERER, "Metal: pipeline cache: %d of %d pipelines preloaded in %.0f ms (%d archive%s)", created, (int)keys.size(),
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
				archives, archives == 1 ? "" : "s");
	});
}

// Writes new pipelines to disk. Called regularly from the render thread.
// The list of variants is what the preload needs, so it's saved even if the compiled code can't be.
static void savePipelineCache(bool final = false)
{
	if (g->useM4)
	{
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			m4SaveArchive(final);
	}
	if (g->newKeys.empty() || g->keysURL == nil)
		return;
	if (g->archive != nil && g->archiveDirty && g->archiveURL != nil)
	{
		NSError *error = nil;
		if (![g->archive serializeToURL:g->archiveURL error:&error])
		{
			// One pipeline the archiver can't handle makes the whole save fail: stop using the archive this session
			WARN_LOG(RENDERER, "Metal: can't save the compiled pipeline cache, keeping only the variant list: %s",
					error != nil ? [[error localizedDescription] UTF8String] : "?");
			g->archive = nil;
		}
		g->archiveDirty = false;
	}
	g->savedKeys.insert(g->newKeys.begin(), g->newKeys.end());
	g->newKeys.clear();
	std::vector<uint64_t> keys(g->savedKeys.begin(), g->savedKeys.end());
	NSData *data = [NSData dataWithBytes:keys.data() length:keys.size() * sizeof(uint64_t)];
	[data writeToURL:g->keysURL atomically:YES];
	DEBUG_LOG(RENDERER, "Metal: pipeline cache saved, %d pipelines", (int)keys.size());
}

id<MTLRenderPipelineState> getPipeline(const DrawState& s)
{
	const uint64_t key = pipelineKey(s);
	{
		std::lock_guard<std::mutex> lock(g->pipelineMutex);
		auto it = g->pipelines.find(key);
		if (it != g->pipelines.end())
			return it->second;
	}
	const auto start = std::chrono::steady_clock::now();
	NSError *error = nil;
	MTLRenderPipelineDescriptor *d = nil;
	id<MTLRenderPipelineState> pipeline = createPipeline(s, &error, &d);
	if (pipeline == nil)
		ERROR_LOG(RENDERER, "Metal: pipeline creation failed (key %llx): %s", (unsigned long long)key,
				error != nil ? [[error localizedDescription] UTF8String] : "?");
	else if (g->savedKeys.count(key) == 0)
	{
		g->newKeys.push_back(key);
		// Keep the compiled code for the next sessions. Not for the per-pixel depth and append pipelines:
		// they write no colour and the Metal archiver rejects them ("expecting 'fragment' stage").
		if (s.oitPass != 0 && s.oitPass != 2)
		{
			if (g->useM4)
				g->m4.archiveDirty = true;
			else if (g->archive != nil && d != nil)
			{
				NSError *archiveError = nil;
				if ([g->archive addRenderPipelineFunctionsWithDescriptor:d error:&archiveError])
					g->archiveDirty = true;
			}
		}
	}
	g->compileMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	{
		std::lock_guard<std::mutex> lock(g->pipelineMutex);
		g->pipelines[key] = pipeline;
	}
	g->newPipelines++;
	return pipeline;
}

id<MTLDepthStencilState> getDepthState(const DrawState& s)
{
	const uint32_t key = (uint32_t)(s.depthFunc & 7) | ((uint32_t)s.depthWrite << 3) | ((uint32_t)(s.stencilMode & 7) << 4);
	auto it = g->depthStates.find(key);
	if (it != g->depthStates.end())
		return it->second;
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = depthCompare(s.depthFunc);
	dd.depthWriteEnabled = s.depthWrite;
	if (s.stencilMode == 3 || s.stencilMode == 4)
	{
		// per-pixel colour pass: select the pixels inside (== 0x81) or outside a modifier volume
		MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
		sd.stencilCompareFunction = s.stencilMode == 3 ? MTLCompareFunctionEqual : MTLCompareFunctionNotEqual;
		sd.stencilFailureOperation = MTLStencilOperationKeep;
		sd.depthFailureOperation = MTLStencilOperationKeep;
		sd.depthStencilPassOperation = MTLStencilOperationKeep;
		sd.readMask = 0xFF;
		sd.writeMask = 0;
		dd.frontFaceStencil = sd;
		dd.backFaceStencil = sd;
	}
	else if (s.stencilMode != 0)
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
	d.supportArgumentBuffers = YES;	// needed for Metal 4 argument tables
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
	dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;	// per-pixel mode reads the depth
	dd.storageMode = MTLStorageModePrivate;
	id<MTLTexture> color = [ctx->getDevice() newTextureWithDescriptor:cd];
	id<MTLTexture> depth = [ctx->getDevice() newTextureWithDescriptor:dd];
	if (color == nil || depth == nil) {
		ERROR_LOG(RENDERER, "Metal: can't create the %d x %d game render target", width, height);
		return false;
	}
	retire(g->gameColor);
	retire(g->gameDepth);
	track(color);
	track(depth);
	g->gameColor = color;
	g->gameDepth = depth;
	g->gameWidth = width;
	g->gameHeight = height;
	NOTICE_LOG(RENDERER, "Metal: game render target %d x %d", width, height);
	return true;
}

// kind: 0 = volume (stencil only), 1 = final (darken), 2 = depth pass (main vertices, depth only)
// naomi2: model-space coordinates, transformed with the Naomi 2 matrices
id<MTLRenderPipelineState> makeModVolPipeline(int kind, bool oitLayout = false, bool naomi2 = false)
{
	const bool final = kind == 1;
	NSError *error = nil;
	id<MTLFunction> vs = [g->library newFunctionWithName:naomi2 ? @"n2ModVolVertex" : @"modVolVertex"];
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

// Per-pixel mode: translucent modifier volume pipeline (mode: ModVolMode)
static id<MTLRenderPipelineState> makeTrModVolPipeline(int mode, bool naomi2)
{
	MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
	setInt(cv, mode, 15);
	NSError *error = nil;
	id<MTLFunction> vs = [g->library newFunctionWithName:naomi2 ? @"n2ModVolVertex" : @"modVolVertex"];
	id<MTLFunction> fs = [g->library newFunctionWithName:@"oitTrModVolFragment" constantValues:cv error:&error];
	if (vs == nil || fs == nil) {
		ERROR_LOG(RENDERER, "Metal: translucent modifier volume shader failed: %s", error != nil ? [[error localizedDescription] UTF8String] : "?");
		return nil;
	}
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = vs;
	d.fragmentFunction = fs;
	d.vertexDescriptor = g->modVolDescriptor;
	d.rasterSampleCount = 1;
	id<MTLRenderPipelineState> pipeline = [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:&error];
	if (pipeline == nil)
		ERROR_LOG(RENDERER, "Metal: translucent modifier volume pipeline failed: %s", error != nil ? [[error localizedDescription] UTF8String] : "?");
	return pipeline;
}

// Per-pixel mode: resolve pipeline (sorts and blends the fragment lists)
static id<MTLRenderPipelineState> makeResolvePipeline(bool dithering)
{
	MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
	setBool(cv, dithering, 10);
	NSError *error = nil;
	id<MTLFunction> vs = [g->library newFunctionWithName:@"fullscreenVertex"];
	id<MTLFunction> fs = [g->library newFunctionWithName:@"oitResolveFragment" constantValues:cv error:&error];
	id<MTLRenderPipelineState> pipeline = nil;
	if (vs != nil && fs != nil)
	{
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction = vs;
		d.fragmentFunction = fs;
		// colour only: the resolve pass doesn't touch the depth and stencil
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		pipeline = [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:&error];
	}
	if (pipeline == nil)
		ERROR_LOG(RENDERER, "Metal: per-pixel resolve pipeline failed: %s", error != nil ? [[error localizedDescription] UTF8String] : "?");
	return pipeline;
}

// Tile memory per-pixel mode: a pipeline for the frame's single render pass (colour + depth/stencil attachments)
static id<MTLRenderPipelineState> makeTilePipeline(NSString *vsName, NSString *fsName, MTLFunctionConstantValues *cv,
		MTLVertexDescriptor *vd, bool writeColor)
{
	NSError *error = nil;
	id<MTLFunction> vs = [g->library newFunctionWithName:vsName];
	id<MTLFunction> fs = cv != nil ? [g->library newFunctionWithName:fsName constantValues:cv error:&error]
			: [g->library newFunctionWithName:fsName];
	if (vs == nil || fs == nil)
	{
		ERROR_LOG(RENDERER, "Metal: tile memory shader %s failed: %s", [fsName UTF8String], error != nil ? [[error localizedDescription] UTF8String] : "?");
		return nil;
	}
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = vs;
	d.fragmentFunction = fs;
	d.vertexDescriptor = vd;
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.colorAttachments[0].blendingEnabled = NO;
	d.colorAttachments[0].writeMask = writeColor ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
	d.depthAttachmentPixelFormat = kDepthStencilFormat;
	d.stencilAttachmentPixelFormat = kDepthStencilFormat;
	id<MTLRenderPipelineState> pipeline = [MetalContext::Instance()->getDevice() newRenderPipelineStateWithDescriptor:d error:&error];
	if (pipeline == nil)
		ERROR_LOG(RENDERER, "Metal: tile memory pipeline %s failed: %s", [fsName UTF8String], error != nil ? [[error localizedDescription] UTF8String] : "?");
	else
		g->tileImageblockLength = std::max(g->tileImageblockLength, pipeline.imageblockSampleLength);
	return pipeline;
}

static void buildTilePipelines()
{
	if (!g->tileShaders || ![MetalContext::Instance()->getDevice() supportsFamily:MTLGPUFamilyApple4])
		return;
	g->tileClearPipeline = makeTilePipeline(@"fullscreenVertex", @"oitTileClearFragment", nil, nil, false);
	for (int i = 0; i < 2; i++)
	{
		MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
		setBool(cv, i == 1, 10);	// dithering
		g->tileResolvePipelines[i] = makeTilePipeline(@"fullscreenVertex", @"oitTileResolveFragment", cv, nil, true);
	}
	bool ok = g->tileClearPipeline != nil && g->tileResolvePipelines[0] != nil && g->tileResolvePipelines[1] != nil;
	for (int mode = 0; mode < 4 && ok; mode++)
		for (int n2 = 0; n2 < (g->n2Supported ? 2 : 1); n2++)
		{
			MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
			setInt(cv, mode, 15);
			g->tileTrModVolPipelines[mode + 4 * n2] = makeTilePipeline(n2 ? @"n2ModVolVertex" : @"modVolVertex",
					@"oitTileTrModVolFragment", cv, g->modVolDescriptor, false);
			ok = ok && g->tileTrModVolPipelines[mode + 4 * n2] != nil;
		}
	// clears the stencil (modifier volumes of the next render pass)
	MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
	sd.stencilCompareFunction = MTLCompareFunctionAlways;
	sd.stencilFailureOperation = MTLStencilOperationZero;
	sd.depthFailureOperation = MTLStencilOperationZero;
	sd.depthStencilPassOperation = MTLStencilOperationZero;
	sd.readMask = 0xFF;
	sd.writeMask = 0xFF;
	MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = MTLCompareFunctionAlways;
	dd.depthWriteEnabled = NO;
	dd.frontFaceStencil = sd;
	dd.backFaceStencil = sd;
	g->tileClearState = [MetalContext::Instance()->getDevice() newDepthStencilStateWithDescriptor:dd];
	g->tileOitSupported = ok && g->tileClearState != nil && g->tileImageblockLength > 0;
	if (g->tileOitSupported)
	{
		// The tile must fit in the tile memory: check with the actual memory the GPU needs for a 16 x 16 tile
		// (an invalid render pass makes Metal 4 abort the app)
		id<MTLDevice> device = MetalContext::Instance()->getDevice();
		const NSUInteger budget = device.maxThreadgroupMemoryLength;
		NSUInteger needed = 0;
		for (id<MTLRenderPipelineState> p : { g->tileClearPipeline, g->tileResolvePipelines[0], g->tileResolvePipelines[1] })
			needed = std::max(needed, [p imageblockMemoryLengthForDimensions:MTLSizeMake(16, 16, 1)]);
		NOTICE_LOG(RENDERER, "Metal: tile memory mode: %d bytes per pixel, %d bytes per 16 x 16 tile, budget %d",
				(int)g->tileImageblockLength, (int)needed, (int)budget);
		// Apple GPUs: at most 64 bytes of explicit imageblock per pixel (Metal feature set tables)
		if (g->tileImageblockLength > 72)
		{
			WARN_LOG(RENDERER, "Metal: tile memory mode: %d bytes per pixel is over the 64 byte limit, using device memory",
					(int)g->tileImageblockLength);
			g->tileOitSupported = false;
		}
		else if (needed == 0 || needed > budget)
		{
			WARN_LOG(RENDERER, "Metal: tile memory mode: the fragments don't fit in the tile memory, using device memory");
			g->tileOitSupported = false;
		}
	}
}

// The fixed pipelines (modifier volumes, depth pass, per-pixel resolve and translucent volumes) aren't in the
// pipeline cache: they're built in the background at startup, so that the first frame using one doesn't stall.
// A frame that needs them before they're ready waits for the build.
static void buildFixedPipelines()
{
	const auto start = std::chrono::steady_clock::now();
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
	g->modVolPipelineOit = makeModVolPipeline(0, true);
	if (g->n2Supported)
	{
		g->modVolPipelineN2 = makeModVolPipeline(0, false, true);
		g->modVolPipelineOitN2 = makeModVolPipeline(0, true, true);
		g->depthPassPipelineN2 = makeModVolPipeline(2, false, true);
	}
	MTLDepthStencilDescriptor *dp = [MTLDepthStencilDescriptor new];
	dp.depthCompareFunction = MTLCompareFunctionGreaterEqual;
	dp.depthWriteEnabled = YES;
	g->depthPassState = [MetalContext::Instance()->getDevice() newDepthStencilStateWithDescriptor:dp];
	for (int i = 0; i < 5; i++)
		g->modVolStates[i] = makeModVolState(i);
	for (int mode = 0; mode < 4; mode++)
	{
		g->trModVolPipelines[mode] = makeTrModVolPipeline(mode, false);
		if (g->n2Supported)
			g->trModVolPipelines[mode + 4] = makeTrModVolPipeline(mode, true);
	}
	g->resolvePipelines[0] = makeResolvePipeline(false);
	g->resolvePipelines[1] = makeResolvePipeline(true);
	buildTilePipelines();
	g->fixedOk = g->modVolPipeline != nil && g->modVolFinalPipeline != nil;
	NOTICE_LOG(RENDERER, "Metal: fixed pipelines ready (%.0f ms)",
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

bool initModVols()
{
	if (g->fixedReady.load(std::memory_order_acquire))
		return g->fixedOk;
	std::lock_guard<std::mutex> lock(g->fixedMutex);
	if (!g->fixedReady.load(std::memory_order_relaxed))
	{
		buildFixedPipelines();
		g->fixedReady.store(true, std::memory_order_release);
	}
	return g->fixedOk;
}

// ---- Texture heaps ----
// Game textures are sub-allocated from a few large heaps: cheaper than one allocation per texture, and
// with Metal 4 only the heaps go in the residency set, not every texture the texture cache creates.
constexpr NSUInteger kHeapSize = 32 * 1024 * 1024;

static id<MTLTexture> heapTexture(MTLTextureDescriptor *td)
{
	if (g->heapsUnsupported)
		return nil;
	id<MTLDevice> device = MetalContext::Instance()->getDevice();
	td.storageMode = MTLStorageModeShared;	// filled by the CPU (replaceRegion)
	const MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:td];
	if (sa.size > kHeapSize / 4)
		return nil;		// large textures get their own allocation
	for (id<MTLHeap> heap : g->heaps)
		if ([heap maxAvailableSizeWithAlignment:sa.align] >= sa.size)
		{
			id<MTLTexture> texture = [heap newTextureWithDescriptor:td];
			if (texture != nil)
				return texture;
		}
	MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
	hd.size = kHeapSize;
	hd.storageMode = MTLStorageModeShared;
	hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
	// heap resources aren't tracked by default: classic Metal needs it (mipmaps are generated by the GPU)
	hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
	hd.type = MTLHeapTypeAutomatic;
	id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
	if (heap == nil)
	{
		WARN_LOG(RENDERER, "Metal: texture heaps unavailable, allocating textures individually");
		g->heapsUnsupported = true;
		return nil;
	}
	heap.label = @"flycast textures";
	track(heap);
	g->heaps.push_back(heap);
	return [heap newTextureWithDescriptor:td];
}

// Releases the heaps left empty, keeping one
static void trimHeaps()
{
	size_t kept = 0;
	for (size_t i = 0; i < g->heaps.size(); i++)
	{
		id<MTLHeap> heap = g->heaps[i];
		if (heap.usedSize == 0 && g->heaps.size() - (i - kept) > 1)
			retire(heap);
		else
			g->heaps[kept++] = heap;
	}
	g->heaps.resize(kept);
}

}	// namespace

bool init(int perPixelLayers, int64_t pixelBufferBytes)
{
	MetalContext *ctx = MetalContext::Instance();
	if (ctx == nullptr)
		return false;
	term();
	g = new State();
	if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
		g->useM4 = m4Init(ctx->getDevice());
	NOTICE_LOG(RENDERER, "Metal: game rendering uses %s%s", g->useM4 ? "the Metal 4 API" : "classic Metal",
			g->useM4 ? (g->m4Present ? ", screen and menu too" : ", screen and menu on classic Metal") : "");

	NSError *error = nil;
	MTLCompileOptions *options = [MTLCompileOptions new];
	const int layers = std::clamp(perPixelLayers, 8, 128);
	options.preprocessorMacros = @{ @"MAX_PIXELS_PER_FRAGMENT": @(layers) };
	// The Naomi 2 and tile memory shaders are appended to the main source. Should they not compile, the rest
	// still works: try without the tile memory shaders, then without the Naomi 2 ones.
	NSString *mainSource = [NSString stringWithUTF8String:kMetalShaderSource];
	NSString *n2Source = [NSString stringWithUTF8String:kMetalN2ShaderSource];
	NSString *tileSource = [NSString stringWithUTF8String:kMetalTileOitShaderSource];
	g->library = [ctx->getDevice() newLibraryWithSource:[[mainSource stringByAppendingString:n2Source] stringByAppendingString:tileSource]
												 options:options
												   error:&error];
	if (g->library != nil)
		g->n2Supported = g->tileShaders = true;
	else
	{
		ERROR_LOG(RENDERER, "Metal: tile memory or Naomi 2 shader compilation failed: %s",
				error != nil ? [[error localizedDescription] UTF8String] : "?");
		error = nil;
		g->library = [ctx->getDevice() newLibraryWithSource:[mainSource stringByAppendingString:n2Source] options:options error:&error];
		if (g->library != nil)
		{
			g->n2Supported = true;
			WARN_LOG(RENDERER, "Metal: per-pixel mode in tile memory unavailable");
		}
		else
		{
			ERROR_LOG(RENDERER, "Metal: Naomi 2 shader compilation failed, Naomi 2 models won't be drawn: %s",
					error != nil ? [[error localizedDescription] UTF8String] : "?");
			error = nil;
			g->library = [ctx->getDevice() newLibraryWithSource:mainSource options:options error:&error];
		}
	}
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
	g->perPixelLayers = layers;
	if (pixelBufferBytes > 0)
		g->oitPixelBufferBytes = pixelBufferBytes;
	// struct Vertex: col1 @28, spc1 @32, u1/v1 @36
	MTLVertexDescriptor *vd1 = [vd copy];
	vd1.attributes[1].offset = 28;
	vd1.attributes[2].offset = 32;
	vd1.attributes[3].offset = 36;
	g->vertexDescriptor1 = vd1;
	// struct Vertex: Naomi 2 normal nx/ny/nz @44
	MTLVertexDescriptor *n2 = [vd copy];
	n2.attributes[4].format = MTLVertexFormatFloat3;
	n2.attributes[4].offset = 44;
	n2.attributes[4].bufferIndex = 0;
	g->n2Descriptor = n2;
	MTLVertexDescriptor *n2v1 = [vd1 copy];
	n2v1.attributes[4].format = MTLVertexFormatFloat3;
	n2v1.attributes[4].offset = 44;
	n2v1.attributes[4].bufferIndex = 0;
	g->n2Descriptor1 = n2v1;
	MTLDepthStencilDescriptor *off = [MTLDepthStencilDescriptor new];
	off.depthCompareFunction = MTLCompareFunctionAlways;
	off.depthWriteEnabled = NO;
	g->disabledDepthState = [ctx->getDevice() newDepthStencilStateWithDescriptor:off];

	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			width:1 height:1 mipmapped:NO];
	td.usage = MTLTextureUsageShaderRead;
	g->dummy = [ctx->getDevice() newTextureWithDescriptor:td];
	const uint32_t white = 0xFFFFFFFF;
	[g->dummy replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&white bytesPerRow:4];
	track(g->dummy);

	NOTICE_LOG(RENDERER, "Metal: MSL library compiled");
	{
		NSURL *guard = cacheFileURL(@"tile-attempt");
		if (guard != nil && [[NSFileManager defaultManager] fileExistsAtPath:guard.path])
		{
			WARN_LOG(RENDERER, "Metal: the last tile memory render pass crashed: tile memory mode disabled (device memory is used)");
			g->tileShaders = false;
			g->tileGuardChecked = true;	// keep the marker: stays disabled for this build
		}
	}
	openPipelineCache();
	preloadPipelines();
	return true;
}

void term()
{
	if (g == nullptr)
		return;
	endGameFrame();
	if (g->useM4) {
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			m4Term();
	}
	g->stopPreload = true;
	if (g->preloadGroup != nil)
		dispatch_group_wait(g->preloadGroup, DISPATCH_TIME_FOREVER);	// the loop stops at the next pipeline
	savePipelineCache(true);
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
	id<MTLTexture> texture = heapTexture(td);
	if (texture == nil)
	{
		texture = [ctx->getDevice() newTextureWithDescriptor:td];
		if (texture == nil)
			return nullptr;
		track(texture);
	}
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

// Generates the pending mipmaps at the start of the frame's command buffer
static void flushMipmaps()
{
	if (g->pendingMipmaps.empty() || !commandBufferActive())
		return;
	encodeGenerateMipmaps(g->pendingMipmaps);
	g->mipmapTextures += (int)g->pendingMipmaps.size();
	g->pendingMipmaps.clear();
}

void releaseHandle(Handle handle)
{
	if (handle == nullptr)
		return;
	id object = CFBridgingRelease(handle);
	// a heap texture isn't in the residency set itself: its heap is
	const bool inHeap = [object conformsToProtocol:@protocol(MTLResource)] && ((id<MTLResource>)object).heap != nil;
	retire(object, !inHeap);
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
	track(texture);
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
		dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;	// per-pixel mode reads the depth
		dd.storageMode = MTLStorageModePrivate;
		retire(g->rttDepth);
		g->rttDepth = [ctx->getDevice() newTextureWithDescriptor:dd];
		if (g->rttDepth == nil)
			return false;
		track(g->rttDepth);
	}
	g->currentIsRtt = true;
	return beginFrameInto((__bridge id<MTLTexture>)target, g->rttDepth, width, height, true);
}

namespace {
struct PendingReadback
{
	id<MTLBuffer> buffer;
	id<MTLCommandBuffer> commandBuffer;	// classic Metal
	uint64_t serial = 0;				// Metal 4 submission
	size_t size = 0;
	bool m4 = false;
};
}

Readback beginReadback(Handle handle, int width, int height)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr)
		return nullptr;
	endGameFrame();
	// The screen pass can't be submitted before the drawable is presented (never happens: readbacks are game work)
	if (g->screenRecording)
		return nullptr;
	id<MTLTexture> texture = handle != nullptr ? (__bridge id<MTLTexture>)handle : g->gameColor;
	if (texture == nil || width < 1 || height < 1 || width > (int)texture.width || height > (int)texture.height)
		return nullptr;
	const NSUInteger bytesPerRow = (NSUInteger)width * 4;
	id<MTLBuffer> buffer = [ctx->getDevice() newBufferWithLength:bytesPerRow * height options:MTLResourceStorageModeShared];
	if (buffer == nil)
		return nullptr;
	PendingReadback *readback = new PendingReadback();
	readback->buffer = buffer;
	readback->size = bytesPerRow * height;
	if (g->useM4)
	{
		track(buffer);
		if (!beginCommandBuffer())
		{
			retire(buffer);
			delete readback;
			return nullptr;
		}
		encodeTextureToBuffer(texture, width, height, buffer);
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			m4Submit();
		readback->serial = g->m4.serial;
		readback->m4 = true;
		return readback;
	}
	g->commandBuffer = [ctx->getQueue() commandBuffer];
	encodeTextureToBuffer(texture, width, height, buffer);
	[g->commandBuffer commit];
	readback->commandBuffer = g->commandBuffer;
	g->commandBuffer = nil;
	return readback;
}

bool finishReadback(Readback handle, void *dst)
{
	PendingReadback *readback = (PendingReadback *)handle;
	if (readback == nullptr)
		return false;
	bool ok = true;
	if (readback->m4)
	{
		if (g == nullptr || !g->useM4)
			ok = false;
		else if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
		{
			m4WaitFor(readback->serial);
			ok = g->m4.event.signaledValue >= readback->serial;
		}
		if (g != nullptr)
			retire(readback->buffer);
	}
	else
	{
		[readback->commandBuffer waitUntilCompleted];
		ok = readback->commandBuffer.status == MTLCommandBufferStatusCompleted;
	}
	if (ok && dst != nullptr)
		memcpy(dst, readback->buffer.contents, readback->size);
	delete readback;
	return ok;
}

bool readRenderTexture(Handle handle, int width, int height, void *dst)
{
	Readback readback = beginReadback(handle, width, height);
	return readback != nullptr && finishReadback(readback, dst);
}

static bool beginFrameInto(id<MTLTexture> color, id<MTLTexture> depth, int width, int height, bool clear)
{
	g->frameStart = std::chrono::steady_clock::now();
	if (!beginCommandBuffer())
		return false;
	flushMipmaps();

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

	if (!startRenderEncoder(rp)) {
		endGameFrame();
		return false;
	}
	g->targetWidth = width;
	g->targetHeight = height;
	MTLViewport viewport = { 0.0, 0.0, (double)width, (double)height, 0.0, 1.0 };
	enc_setViewport(viewport);
	enc_setScissor((MTLScissorRect){ 0, 0, (NSUInteger)width, (NSUInteger)height });
	// Same as the Vulkan renderer (counter-clockwise). The vertex shader's y flip only compensates for
	// Metal's y-up NDC: the triangles end up at the same window positions, and both APIs determine the
	// winding in window coordinates.
	enc_setWinding(MTLWindingCounterClockwise);
	enc_setFragmentTexture(g->dummy, 0);
	enc_setFragmentSampler(getSampler(SamplerDesc()), 0);
	g->statePipelineOk = true;
	return true;
}

void endGameFrame()
{
	if (g == nullptr)
		return;
	if (encActive())
		enc_end();
	// a screen pass being recorded is submitted when the drawable is presented
	if (commandBufferActive() && !g->screenRecording) {
		if (g->useM4)
		{
			if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
				m4Submit();
		}
		else
		{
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
		}
		g->encodeMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g->frameStart).count();
		if (!g->currentIsRtt)
		{
			const auto end = std::chrono::steady_clock::now();
			if (g->lastFrameEnd.time_since_epoch().count() != 0)
			{
				const double gap = std::chrono::duration<double, std::milli>(end - g->lastFrameEnd).count();
				if (gap < 2000.0)	// longer: the game was paused or the menu open
				{
					g->maxFrameGapMs = std::max(g->maxFrameGapMs, gap);
					// a frame much longer than the previous one (a game running at 30 fps isn't hitching)
					if (gap > 42.0 && gap > 1.9 * g->prevFrameGapMs)
						g->hitches++;
					g->prevFrameGapMs = gap;
				}
			}
			g->lastFrameEnd = end;
		}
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
			// The thermal state, logged when it changes: a hot device slows down its GPU and CPU
			const int thermal = (int)[NSProcessInfo processInfo].thermalState;
			static const char *const thermalNames[] = { "nominal", "fair", "serious", "critical" };
			if (thermal != g->thermalState)
			{
				NOTICE_LOG(RENDERER, "Metal: device thermal state %s (was %s)", thermalNames[std::clamp(thermal, 0, 3)],
						thermalNames[std::clamp(g->thermalState, 0, 3)]);
				g->thermalState = thermal;
			}
			// Windows with hitches are logged at the default log level, the others with Info
			const bool slow = g->hitches > 0;
			char line[1024];
			snprintf(line, sizeof(line), "%s(%s): %.1f rendered fps, %.1f presented fps | per frame: process %.2f ms, encode %.2f ms, Present %.2f ms, drawable wait %.2f ms (max %.1f), GPU %.2f ms | %d hitches (longest frame %.0f ms) | %.0f draws, %d tex uploads, %d mipmapped, %d new pipelines (%.1f ms compiling), %d RTT passes, target %dx%d, thermal %s",
					slow ? "Metal slow frames " : "Metal perf ",
					g->useM4 ? "Metal 4" : "classic", g->frames / wallS, presentWallMs > 0 ? (presents - 1) * 1000.0 / presentWallMs : 0.0,
					g->processMs / g->frames, g->encodeMs / g->frames, g->presentMs / g->frames,
					presents > 0 ? waitMs / presents : 0.0, maxWaitMs, g->gpuMs.load() / gf,
					g->hitches, g->maxFrameGapMs,
					(double)g->draws / g->frames, g->textureUploads, g->mipmapTextures, g->newPipelines, g->compileMs, g->rttPasses, g->gameWidth, g->gameHeight,
					thermalNames[std::clamp(thermal, 0, 3)]);
			bool notice = slow;
			if (g->tileFrames > 0)
			{
				// tile memory: how often a pixel had more layers than fit (counted up to the last finished
				// frame), shown at the default level when it happens: it's what makes this mode inexact
				const size_t len = strlen(line);
				snprintf(line + len, sizeof(line) - len, " | tile layers per frame: %.0f merged, %.0f dropped",
						(double)g->tileMerged / g->tileFrames, (double)g->tileDropped / g->tileFrames);
				notice = notice || g->tileDropped > 0 || g->tileMerged > 0;
				g->tileMerged = g->tileDropped = 0;
				g->tileFrames = 0;
			}
			if (notice)
				NOTICE_LOG(RENDERER, "%s", line);
			else
				INFO_LOG(RENDERER, "%s", line);
			g->hitches = 0;
			g->maxFrameGapMs = 0;
			g->compileMs = 0;
			savePipelineCache();
			trimHeaps();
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
	g->n2Lights = nil;
	g->frameUniformsSet = false;
	g->oitActive = false;
	g->oitLayout = false;
	g->oitAttachmentless = false;
	g->tileOit = false;
}

bool gameFrameActive() {
	return encActive();
}

bool hasGameTarget() {
	return g != nullptr && g->gameColor != nil;
}

void uploadGeometry(const void *vertices, size_t vertexBytes, const void *indices, size_t indexBytes)
{
	if (!gameFrameActive())
		return;
	g->vertexBuffer = nil;
	g->indexBuffer = nil;
	g->vertexOffset = g->indexOffset = g->indexLength = 0;
	if (g->useM4)
	{
		// Metal 4: per-submission upload ring (resident, recycled once the GPU is done)
		if (vertexBytes != 0) {
			void *dst = ringAlloc(vertexBytes, g->vertexBuffer, g->vertexOffset);
			if (dst != nullptr) memcpy(dst, vertices, vertexBytes);
			else g->vertexBuffer = nil;
		}
		if (indexBytes != 0) {
			void *dst = ringAlloc(indexBytes, g->indexBuffer, g->indexOffset);
			if (dst != nullptr) memcpy(dst, indices, indexBytes);
			else g->indexBuffer = nil;
		}
	}
	else
	{
		id<MTLDevice> device = MetalContext::Instance()->getDevice();
		g->vertexBuffer = vertexBytes != 0 ? [device newBufferWithBytes:vertices length:vertexBytes options:MTLResourceStorageModeShared] : nil;
		g->indexBuffer = indexBytes != 0 ? [device newBufferWithBytes:indices length:indexBytes options:MTLResourceStorageModeShared] : nil;
	}
	if (g->indexBuffer != nil)
		g->indexLength = indexBytes;
	if (g->vertexBuffer != nil)
		enc_setVertexBuffer(g->vertexBuffer, g->vertexOffset, 0);
}

// Binds the frame's geometry, uniforms and tables on the current encoder
static void bindFrameState()
{
	if (g->vertexBuffer != nil)
		enc_setVertexBuffer(g->vertexBuffer, g->vertexOffset, 0);
	if (g->modVolBuffer != nil)
		enc_setVertexBuffer(g->modVolBuffer, g->modVolOffset, 2);
	if (g->n2Lights != nil)
		enc_setVertexBuffer(g->n2Lights, g->n2LightsOffset, 5);
	if (g->frameUniformsSet)
	{
		enc_setVertexBytes(&g->vtxUniforms, sizeof(g->vtxUniforms), 1);
		enc_setFragmentBytes(&g->fragUniforms, sizeof(g->fragUniforms), 0);
	}
	SamplerDesc fogSampler;
	fogSampler.linear = true;
	fogSampler.clampU = fogSampler.clampV = true;
	SamplerDesc palSampler;
	palSampler.clampU = palSampler.clampV = true;
	enc_setFragmentTexture(g->dummy, 0);
	enc_setFragmentSampler(getSampler(SamplerDesc()), 0);
	enc_setFragmentTexture((g->fogTexture != nil ? g->fogTexture : g->dummy), 1);
	enc_setFragmentSampler(getSampler(fogSampler), 1);
	enc_setFragmentTexture((g->paletteTexture != nil ? g->paletteTexture : g->dummy), 2);
	enc_setFragmentSampler(getSampler(palSampler), 2);
	if (g->oitActive && g->tileOit)
	{
		if (g->oitTrParams != nil)
			enc_setFragmentBuffer(g->oitTrParams, g->trParamsOffset, 7);
		if (g->tileStatsCur != nil)
			enc_setFragmentBuffer(g->tileStatsCur, 0, 6);
	}
	else if (g->oitActive)
	{
		const uint32_t oitUniforms[2] = { g->oitPixelCount, (uint32_t)g->oitStride };
		enc_setFragmentBytes(oitUniforms, sizeof(oitUniforms), 8);
		enc_setFragmentBuffer(g->oitPixels, 0, 4);
		enc_setFragmentBuffer(g->oitPointers, 0, 5);
		enc_setFragmentBuffer(g->oitCounter, 0, 6);
		if (g->oitTrParams != nil)
			enc_setFragmentBuffer(g->oitTrParams, g->trParamsOffset, 7);
		if (g->oitAttachmentless)
			enc_setFragmentTexture(g->oitDepth, 3);	// opaque depth, for the manual depth test
	}
	const int polyNumber = 0;
	enc_setVertexBytes(&polyNumber, sizeof(polyNumber), 3);
}

void setFrameUniforms(const VertexUniforms& vertex, const FragmentUniforms& fragment, Handle fogTexture, Handle paletteTexture)
{
	if (!gameFrameActive())
		return;
	g->vtxUniforms = vertex;
	g->fragUniforms = fragment;
	g->fogTexture = fogTexture != nullptr ? (__bridge id<MTLTexture>)fogTexture : nil;
	g->paletteTexture = paletteTexture != nullptr ? (__bridge id<MTLTexture>)paletteTexture : nil;
	g->frameUniformsSet = true;
	bindFrameState();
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
	enc_setScissor((MTLScissorRect){ (NSUInteger)x, (NSUInteger)y, (NSUInteger)width, (NSUInteger)height });
}

void setPolyConstants(const PolyConstants& constants)
{
	if (!gameFrameActive())
		return;
	enc_setFragmentBytes(&constants, sizeof(constants), 1);
}

void setState(const DrawState& state)
{
	if (!gameFrameActive())
		return;
	// The depth pass of the polygons without alpha test only computes the depth: one pipeline for all their
	// shading variants (what still matters: the vertex layout and transform, and the tile clipping)
	DrawState pipelineState = state;
	if (state.oitPass == 0 && !state.alphaTest)
	{
		pipelineState = DrawState();
		pipelineState.oitPass = 0;
		pipelineState.insideClip = state.insideClip;
		pipelineState.area1 = state.area1;
		pipelineState.naomi2 = state.naomi2;
	}
	if (state.oitPass == 2)
		pipelineState.tileOit = g->tileOit;
		pipelineState.tileMerge = g->tileOit && g->tileMergeEnabled;
	id<MTLRenderPipelineState> pipeline = getPipeline(pipelineState);
	g->statePipelineOk = pipeline != nil;
	if (pipeline == nil)
		return;
	enc_setPipeline(pipeline);
	if (state.oitPass == 2 && g->tileOit)
	{
		// translucent fragments in tile memory: the depth test against the opaque depth is done by the
		// hardware (greater or equal, no depth write)
		DrawState ds;
		ds.depthFunc = 6;
		ds.depthWrite = false;
		ds.stencilMode = 0;
		enc_setDepthStencil(getDepthState(ds));
	}
	else if (state.oitPass != 2)
	{
		enc_setDepthStencil(getDepthState(state));
		enc_setStencilRef(state.stencilMode == 2 ? 0x80 : state.stencilMode >= 3 ? 0x81 : 0);
	}
	enc_setCull(state.cullMode == 3 ? MTLCullModeBack : state.cullMode == 2 ? MTLCullModeFront : MTLCullModeNone);
	g->triangleList = state.triangleList;
}

void bindTexture(Handle texture, const SamplerDesc& sampler)
{
	if (!gameFrameActive())
		return;
	enc_setFragmentTexture((texture != nullptr ? (__bridge id<MTLTexture>)texture : g->dummy), 0);
	enc_setFragmentSampler(getSampler(sampler), 0);
}

void drawIndexed(uint32_t firstIndex, uint32_t indexCount)
{
	if (!gameFrameActive() || !g->statePipelineOk || g->indexBuffer == nil || g->vertexBuffer == nil)
		return;
	if ((size_t)(firstIndex + indexCount) * 4 > g->indexLength)
		return;
	g->draws++;
	enc_drawIndexed(g->triangleList ? MTLPrimitiveTypeTriangle : MTLPrimitiveTypeTriangleStrip, indexCount, g->indexBuffer, g->indexOffset + (NSUInteger)firstIndex * 4);
}

bool screenUsesMetal4() {
	return g != nullptr && g->useM4 && g->m4Present;
}

// Starts (or continues) the drawable's render pass on the Metal 4 queue
// ---------------------------------------------------------------------------------------------
// MetalFX spatial upscaling. The game is rendered at the internal resolution; when that's smaller than
// the size it's shown at, MetalFX upscales it to exactly that size (sharper than a bilinear stretch), and
// the screen pass then copies it 1:1. Encoded in the screen command buffer, before the drawable's pass.
// ---------------------------------------------------------------------------------------------

void requestUpscale(int outWidth, int outHeight)
{
	if (g == nullptr)
		return;
	g->fxReqW = outWidth;
	g->fxReqH = outHeight;
	g->fxReady = false;
}

#define FX_API API_AVAILABLE(ios(16.0), macos(13.0), tvos(16.0))

// The scaler and its output texture for these sizes. false if MetalFX can't be used.
FX_API static bool fxEnsure(int inW, int inH, int outW, int outH, bool m4)
{
	if (g->fxInW == inW && g->fxInH == inH && g->fxOutW == outW && g->fxOutH == outH && g->fxM4 == m4)
	{
		if (g->fxFailed)
			return false;
		if (g->fxScaler != nil)
			return true;
	}
	MetalContext *ctx = MetalContext::Instance();
	id<MTLDevice> device = ctx->getDevice();
	retire(g->fxScaler, false);
	retire(g->fxOutput);
	g->fxScaler = nil;
	g->fxOutput = nil;
	g->fxInW = inW;
	g->fxInH = inH;
	g->fxOutW = outW;
	g->fxOutH = outH;
	g->fxM4 = m4;
	g->fxFailed = true;
	const auto start = std::chrono::steady_clock::now();

	MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
	d.colorTextureFormat = g->gameColor.pixelFormat;
	d.outputTextureFormat = g->gameColor.pixelFormat;
	d.inputWidth = inW;
	d.inputHeight = inH;
	d.outputWidth = outW;
	d.outputHeight = outH;
	d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;	// the game image is sRGB-encoded
	id scaler = nil;
	if (m4)
	{
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			if ([MTLFXSpatialScalerDescriptor supportsMetal4FX:device] && g->m4.plainCompiler != nil)
				scaler = [d newSpatialScalerWithDevice:device compiler:(id<MTL4Compiler>)g->m4.plainCompiler];
	}
	else if ([MTLFXSpatialScalerDescriptor supportsDevice:device])
		scaler = [d newSpatialScalerWithDevice:device];
	if (scaler == nil)
	{
		if (!g->fxUnsupportedLogged)
			WARN_LOG(RENDERER, "Metal: MetalFX spatial upscaling unavailable (%s), using a plain stretch", m4 ? "Metal 4" : "classic Metal");
		g->fxUnsupportedLogged = true;
		return false;
	}
	id<MTLFXSpatialScalerBase> base = (id<MTLFXSpatialScalerBase>)scaler;
	if ((g->gameColor.usage & base.colorTextureUsage) != base.colorTextureUsage)
	{
		if (!g->fxUnsupportedLogged)
			WARN_LOG(RENDERER, "Metal: MetalFX needs game target usage %x (has %x)", (int)base.colorTextureUsage, (int)g->gameColor.usage);
		g->fxUnsupportedLogged = true;
		return false;
	}
	MTLTextureDescriptor *od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:g->gameColor.pixelFormat
			width:outW height:outH mipmapped:NO];
	od.usage = base.outputTextureUsage | MTLTextureUsageShaderRead;
	od.storageMode = MTLStorageModePrivate;
	id<MTLTexture> output = [device newTextureWithDescriptor:od];
	if (output == nil)
		return false;
	if (m4)
	{
		if (g->fxFence == nil)
			g->fxFence = [device newFence];
		if (g->fxScratch == nil) {
			g->fxScratch = [device newBufferWithLength:16 options:MTLResourceStorageModePrivate];
			track(g->fxScratch);
		}
		if (g->fxFence == nil || g->fxScratch == nil)
			return false;
	}
	track(output);
	g->fxScaler = scaler;
	g->fxOutput = output;
	g->fxFailed = false;
	NOTICE_LOG(RENDERER, "Metal: MetalFX spatial upscaling %d x %d to %d x %d (%s, set up in %.0f ms)", inW, inH, outW, outH,
			m4 ? "Metal 4" : "classic Metal",
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
	return true;
}

// Whether the requested upscale applies to this screen pass, and sets up the scaler
static bool fxPrepare(bool m4)
{
	const int outW = g->fxReqW;
	const int outH = g->fxReqH;
	g->fxReqW = g->fxReqH = 0;
	g->fxReady = false;
	if (outW <= 0 || outH <= 0 || g->gameColor == nil || g->useM4 != m4)
		return false;
	const int inW = (int)g->gameWidth;
	const int inH = (int)g->gameHeight;
	if (inW > outW || inH > outH || (inW == outW && inH == outH))
	{
		// not an upscale: a plain stretch (or downscale) is used
		if (!g->fxLargerLogged)
			NOTICE_LOG(RENDERER, "Metal: MetalFX not used: the game image (%d x %d) isn't smaller than the screen area (%d x %d)",
					inW, inH, outW, outH);
		g->fxLargerLogged = true;
		return false;
	}
	g->fxLargerLogged = false;
	if (@available(iOS 16.0, macOS 13.0, tvOS 16.0, *))
		return fxEnsure(inW, inH, outW, outH, m4);
	return false;
}

static void fxEncodeClassic()
{
	if (!fxPrepare(false))
		return;
	if (@available(iOS 16.0, macOS 13.0, tvOS 16.0, *)) {} else return;
	MetalContext *ctx = MetalContext::Instance();
	id<MTLCommandBuffer> cb = [ctx->getQueue() commandBuffer];
	if (cb == nil)
		return;
	id<MTLFXSpatialScaler> scaler = (id<MTLFXSpatialScaler>)g->fxScaler;
	scaler.colorTexture = g->gameColor;
	scaler.outputTexture = g->fxOutput;
	scaler.inputContentWidth = g->fxInW;
	scaler.inputContentHeight = g->fxInH;
	[scaler encodeToCommandBuffer:cb];
	State *state = g;
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		if (g != state)
			return;
		const double ms = (done.GPUEndTime - done.GPUStartTime) * 1000.0;
		double expected = state->gpuMs.load();
		while (!state->gpuMs.compare_exchange_weak(expected, expected + ms)) {}
	}];
	// same queue as the game frame, committed after it: the game target is finished first (tracked textures)
	[cb commit];
	g->fxReady = true;
}

// Into the screen command buffer, before the drawable's render pass is opened
M4_API static void fxEncodeM4()
{
	if (!fxPrepare(true))
		return;
	id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)g->m4.commandBuffer;
	// The game frame was rendered by an earlier submission: a blit waits for it, then signals the fence
	// that MetalFX waits on (and updates when it's done)
	id<MTL4ComputeCommandEncoder> wait = [cb computeCommandEncoder];
	if (wait == nil)
		return;
	[wait barrierAfterQueueStages:kAllGraphicsStages beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
	[wait fillBuffer:g->fxScratch range:NSMakeRange(0, 4) value:0];
	[wait updateFence:g->fxFence afterEncoderStages:MTLStageBlit];
	[wait endEncoding];
	id<MTL4FXSpatialScaler> scaler = (id<MTL4FXSpatialScaler>)g->fxScaler;
	scaler.colorTexture = g->gameColor;
	scaler.outputTexture = g->fxOutput;
	scaler.inputContentWidth = g->fxInW;
	scaler.inputContentHeight = g->fxInH;
	scaler.fence = g->fxFence;
	[scaler encodeToCommandBuffer:cb];
	g->fxReady = true;
}

M4_API static bool m4BeginScreen()
{
	MetalContext *ctx = MetalContext::Instance();
	// the game frame is submitted first: it doesn't have to wait for a drawable
	endGameFrame();
	if (g->screen4 != nil)
		return true;
	if (!ctx->beginFrame())
		return false;
	id<CAMetalDrawable> drawable = ctx->getDrawable();
	if (!g->m4.recording && !beginCommandBuffer())
		return false;
	g->screenRecording = true;
	fxEncodeM4();
	MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
	rp.colorAttachments[0].texture = drawable.texture;
	rp.colorAttachments[0].loadAction = g->screenStarted ? MTLLoadActionLoad : MTLLoadActionClear;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTL4RenderCommandEncoder> enc = [(id<MTL4CommandBuffer>)g->m4.commandBuffer renderCommandEncoderWithDescriptor:rp];
	if (enc == nil)
		return false;
	// the game target was written by earlier submissions
	[enc barrierAfterQueueStages:kAllGraphicsStages beforeStages:(MTLStageVertex | MTLStageFragment)
			visibilityOptions:MTL4VisibilityOptionDevice];
	if (g->fxReady)
	{
		// and the upscaled image by MetalFX, just before
		[enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit) beforeStages:MTLStageFragment
				visibilityOptions:MTL4VisibilityOptionDevice];
		[enc waitForFence:g->fxFence beforeEncoderStages:MTLStageFragment];
	}
	[enc setArgumentTable:(id<MTL4ArgumentTable>)g->m4.vertexTable atStages:MTLRenderStageVertex];
	[enc setArgumentTable:(id<MTL4ArgumentTable>)g->m4.fragmentTable atStages:MTLRenderStageFragment];
	MTLViewport viewport = { 0.0, 0.0, (double)drawable.texture.width, (double)drawable.texture.height, 0.0, 1.0 };
	[enc setViewport:viewport];
	g->screen4 = enc;
	g->screenStarted = true;
	return true;
}

bool beginScreenPass()
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr)
		return false;
	if (screenUsesMetal4())
	{
		bool ok = false;
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			ok = m4BeginScreen();
		return ok;
	}
	// make sure the offscreen frame is submitted before the drawable's command buffer
	endGameFrame();
	if (ctx->getCommandBuffer() == nil)	// the drawable's pass isn't started yet
		fxEncodeClassic();
	else
		g->fxReqW = g->fxReqH = 0;
	return ctx->beginRenderPass(MTLClearColorMake(0, 0, 0, 1)) != nil;
}

void uploadModVolGeometry(const void *triangles, size_t bytes)
{
	if (!gameFrameActive())
		return;
	g->modVolBuffer = nil;
	g->modVolOffset = g->modVolLength = 0;
	if (bytes != 0)
	{
		if (g->useM4) {
			void *dst = ringAlloc(bytes, g->modVolBuffer, g->modVolOffset);
			if (dst != nullptr) memcpy(dst, triangles, bytes);
			else g->modVolBuffer = nil;
		}
		else
			g->modVolBuffer = [MetalContext::Instance()->getDevice() newBufferWithBytes:triangles length:bytes options:MTLResourceStorageModeShared];
	}
	if (g->modVolBuffer != nil)
	{
		g->modVolLength = bytes;
		enc_setVertexBuffer(g->modVolBuffer, g->modVolOffset, 2);
	}
}

bool naomi2Supported() {
	return g != nullptr && g->n2Supported;
}

void uploadN2LightModels(const void *models, size_t bytes)
{
	if (!gameFrameActive())
		return;
	// The vertex shader reads a light model even with no lights: always upload one
	static const uint8_t empty[kN2LightModelSize] = {};
	if (bytes < kN2LightModelSize)
	{
		models = empty;
		bytes = kN2LightModelSize;
	}
	g->n2Lights = nil;
	g->n2LightsOffset = 0;
	g->n2LightsLength = 0;
	if (g->useM4)
	{
		void *dst = ringAlloc(bytes, g->n2Lights, g->n2LightsOffset);
		if (dst != nullptr)
			memcpy(dst, models, bytes);
		else
			g->n2Lights = nil;
	}
	else
		g->n2Lights = [MetalContext::Instance()->getDevice() newBufferWithBytes:models length:bytes options:MTLResourceStorageModeShared];
	if (g->n2Lights != nil)
	{
		g->n2LightsLength = bytes;
		enc_setVertexBuffer(g->n2Lights, g->n2LightsOffset, 5);
	}
}

void setN2Polygon(const N2PolyUniforms& uniforms, int lightModel)
{
	if (!gameFrameActive())
		return;
	static_assert(sizeof(N2PolyUniforms) == 224, "N2PolyUniforms must match the MSL struct");
	enc_setVertexBytes(&uniforms, sizeof(uniforms), 4);
	if (g->n2Lights != nil)
	{
		NSUInteger offset = lightModel > 0 ? (NSUInteger)lightModel * kN2LightModelSize : 0;
		if (offset + kN2LightModelSize > g->n2LightsLength)
			offset = 0;
		enc_setVertexBuffer(g->n2Lights, g->n2LightsOffset + offset, 5);
	}
}

void drawModVol(ModVolMode mode, int cullMode, uint32_t firstTriangle, uint32_t triangleCount, bool naomi2)
{
	if (!gameFrameActive() || g->modVolBuffer == nil || triangleCount == 0 || !initModVols())
		return;
	if ((size_t)(firstTriangle + triangleCount) * 36 > g->modVolLength)
		return;
	const int m = (int)mode;
	id<MTLRenderPipelineState> pipeline = naomi2 ? (g->oitLayout ? g->modVolPipelineOitN2 : g->modVolPipelineN2)
			: g->oitLayout ? g->modVolPipelineOit : g->modVolPipeline;
	if (pipeline == nil)
		return;
	enc_setPipeline(pipeline);
	enc_setDepthStencil(g->modVolStates[m]);
	enc_setStencilRef(m == 2 || m == 3 ? 1 : 2);
	enc_setCull(cullMode == 3 ? MTLCullModeBack : cullMode == 2 ? MTLCullModeFront : MTLCullModeNone);
	g->statePipelineOk = false;	// the next polygon must set its own pipeline
	g->draws++;
	enc_draw(MTLPrimitiveTypeTriangle, firstTriangle * 3, triangleCount * 3);
}

void drawDepthPass(int cullMode, uint32_t firstIndex, uint32_t indexCount, bool naomi2)
{
	if (!gameFrameActive() || g->indexBuffer == nil || g->vertexBuffer == nil || indexCount == 0 || !initModVols())
		return;
	id<MTLRenderPipelineState> pipeline = naomi2 ? g->depthPassPipelineN2 : g->depthPassPipeline;
	if (pipeline == nil)
		return;
	if ((size_t)(firstIndex + indexCount) * 4 > g->indexLength)
		return;
	enc_setPipeline(pipeline);
	enc_setDepthStencil(g->depthPassState);
	enc_setCull(cullMode == 3 ? MTLCullModeBack : cullMode == 2 ? MTLCullModeFront : MTLCullModeNone);
	const float unused = 0.f;
	enc_setFragmentBytes(&unused, sizeof(unused), 3);
	g->statePipelineOk = false;
	g->draws++;
	enc_drawIndexed(MTLPrimitiveTypeTriangle, indexCount, g->indexBuffer, g->indexOffset + (NSUInteger)firstIndex * 4);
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
	if (g->indexLength < 4 * 4)
		return;
	enc_setPipeline(g->modVolFinalPipeline);
	enc_setDepthStencil(g->modVolStates[4]);
	enc_setStencilRef(0x81);
	enc_setCull(MTLCullModeNone);
	enc_setFragmentBytes(&shadowAlpha, sizeof(shadowAlpha), 3);
	g->statePipelineOk = false;
	g->draws++;
	enc_drawIndexed(MTLPrimitiveTypeTriangleStrip, 4, g->indexBuffer, g->indexOffset);
}

// Scissor of a viewport, clipped to the drawable. false if nothing is visible.
static bool screenScissor(int viewX, int viewY, int viewWidth, int viewHeight, MTLScissorRect& rect)
{
	MetalContext *ctx = MetalContext::Instance();
	int sx = viewX < 0 ? 0 : viewX;
	int sy = viewY < 0 ? 0 : viewY;
	int sw = viewWidth - (sx - viewX);
	int sh = viewHeight - (sy - viewY);
	if (sx + sw > ctx->getWidth()) sw = ctx->getWidth() - sx;
	if (sy + sh > ctx->getHeight()) sh = ctx->getHeight() - sy;
	if (sw <= 0 || sh <= 0)
		return false;
	rect = (MTLScissorRect){ (NSUInteger)sx, (NSUInteger)sy, (NSUInteger)sw, (NSUInteger)sh };
	return true;
}

M4_API static bool m4PresentTexture(id<MTLTexture> texture, int viewX, int viewY, int viewWidth, int viewHeight,
		const float *quad, bool rotate, bool nearest, bool ignoreAlpha)
{
	if (!m4BeginScreen())
		return false;
	MetalContext *ctx = MetalContext::Instance();
	id<MTLRenderPipelineState> pipeline = getQuadPipeline(rotate, ignoreAlpha, ctx->getColorFormat());
	MTLScissorRect scissor;
	if (pipeline == nil || !screenScissor(viewX, viewY, viewWidth, viewHeight, scissor))
		return false;
	id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)g->screen4;
	[enc setRenderPipelineState:pipeline];
	MTLViewport viewport = { (double)viewX, (double)viewY, (double)viewWidth, (double)viewHeight, 0.0, 1.0 };
	[enc setViewport:viewport];
	[enc setScissorRect:scissor];
	[enc setCullMode:MTLCullModeNone];
	m4SetBytes(VT4, quad, 20 * sizeof(float), 0);
	SamplerDesc sd;
	sd.linear = !nearest;
	sd.clampU = sd.clampV = true;
	[FT4 setTexture:texture.gpuResourceID atIndex:0];
	[FT4 setSamplerState:getSampler(sd).gpuResourceID atIndex:0];
	[enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	return true;
}

bool presentTexture(Handle handle, int viewX, int viewY, int viewWidth, int viewHeight,
		const float *quad, bool rotate, bool nearest, bool ignoreAlpha)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr)
		return false;
	id<MTLTexture> texture = handle != nullptr ? (__bridge id<MTLTexture>)handle
			: g->fxReady && g->fxOutput != nil ? g->fxOutput : g->gameColor;
	if (texture == nil || viewWidth <= 0 || viewHeight <= 0)
		return false;
	if (screenUsesMetal4())
	{
		bool ok = false;
		if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
			ok = m4PresentTexture(texture, viewX, viewY, viewWidth, viewHeight, quad, rotate, nearest, ignoreAlpha);
		return ok;
	}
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

// ---------------------------------------------------------------------------------------------
// ImGui on the Metal 4 queue. The ImGui Metal backend stays the registered backend (it creates and
// updates the font textures); only the drawing is done here, with the same shaders.
// ---------------------------------------------------------------------------------------------

static const char *kImGuiShaderSource = R"(
#include <metal_stdlib>
using namespace metal;
struct Uniforms { float4x4 projectionMatrix; };
struct VertexIn {
	float2 position  [[attribute(0)]];
	float2 texCoords [[attribute(1)]];
	uchar4 color     [[attribute(2)]];
};
struct VertexOut {
	float4 position [[position]];
	float2 texCoords;
	float4 color;
};
vertex VertexOut imguiVertex(VertexIn in [[stage_in]], constant Uniforms &uniforms [[buffer(1)]]) {
	VertexOut out;
	out.position = uniforms.projectionMatrix * float4(in.position, 0, 1);
	out.texCoords = in.texCoords;
	out.color = float4(in.color) / float4(255.0);
	return out;
}
fragment half4 imguiFragment(VertexOut in [[stage_in]], texture2d<half, access::sample> texture [[texture(0)]]) {
	constexpr sampler linearSampler(coord::normalized, min_filter::linear, mag_filter::linear, mip_filter::linear);
	return half4(in.color) * texture.sample(linearSampler, in.texCoords);
}
)";

static id<MTLRenderPipelineState> getImGuiPipeline()
{
	if (g->imguiPipeline != nil)
		return g->imguiPipeline;
	MetalContext *ctx = MetalContext::Instance();
	id<MTLDevice> device = ctx->getDevice();
	NSError *error = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kImGuiShaderSource] options:nil error:&error];
	if (library == nil)
	{
		ERROR_LOG(RENDERER, "Metal: ImGui shaders failed: %s", error != nil ? [[error localizedDescription] UTF8String] : "?");
		return nil;
	}
	MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
	vd.attributes[0].offset = offsetof(ImDrawVert, pos);
	vd.attributes[0].format = MTLVertexFormatFloat2;
	vd.attributes[0].bufferIndex = 0;
	vd.attributes[1].offset = offsetof(ImDrawVert, uv);
	vd.attributes[1].format = MTLVertexFormatFloat2;
	vd.attributes[1].bufferIndex = 0;
	vd.attributes[2].offset = offsetof(ImDrawVert, col);
	vd.attributes[2].format = MTLVertexFormatUChar4;
	vd.attributes[2].bufferIndex = 0;
	vd.layouts[0].stepRate = 1;
	vd.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
	vd.layouts[0].stride = sizeof(ImDrawVert);
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [library newFunctionWithName:@"imguiVertex"];
	d.fragmentFunction = [library newFunctionWithName:@"imguiFragment"];
	d.vertexDescriptor = vd;
	MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
	ca.pixelFormat = ctx->getColorFormat();
	ca.blendingEnabled = YES;
	ca.rgbBlendOperation = MTLBlendOperationAdd;
	ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
	ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	ca.alphaBlendOperation = MTLBlendOperationAdd;
	ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
	ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	g->imguiPipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
	if (g->imguiPipeline == nil)
		ERROR_LOG(RENDERER, "Metal: ImGui pipeline failed: %s", error != nil ? [[error localizedDescription] UTF8String] : "?");
	return g->imguiPipeline;
}

M4_API static void m4SetupImGuiState(ImDrawData *drawData, id<MTLRenderPipelineState> pipeline, int fbWidth, int fbHeight)
{
	id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)g->screen4;
	[enc setRenderPipelineState:pipeline];
	[enc setCullMode:MTLCullModeNone];
	MTLViewport viewport = { 0.0, 0.0, (double)fbWidth, (double)fbHeight, 0.0, 1.0 };
	[enc setViewport:viewport];
	const float L = drawData->DisplayPos.x;
	const float R = drawData->DisplayPos.x + drawData->DisplaySize.x;
	const float T = drawData->DisplayPos.y;
	const float B = drawData->DisplayPos.y + drawData->DisplaySize.y;
	const float projection[4][4] = {
		{ 2.0f / (R - L), 0.0f, 0.0f, 0.0f },
		{ 0.0f, 2.0f / (T - B), 0.0f, 0.0f },
		{ 0.0f, 0.0f, 1.0f, 0.0f },
		{ (R + L) / (L - R), (T + B) / (B - T), 0.0f, 1.0f },
	};
	m4SetBytes(VT4, projection, sizeof(projection), 1);
}

M4_API static bool m4DrawImGui(ImDrawData *drawData, bool drawLast)
{
	if (!m4BeginScreen())
		return false;
	if (drawLast)
	{
		drawLastFrame();
		if (!m4BeginScreen())	// drawing the last frame may have closed the screen encoder
			return false;
	}
	const int fbWidth = (int)(drawData->DisplaySize.x * drawData->FramebufferScale.x);
	const int fbHeight = (int)(drawData->DisplaySize.y * drawData->FramebufferScale.y);
	if (fbWidth <= 0 || fbHeight <= 0)
		return true;
	// Texture requests (font atlas), handled by the ImGui Metal backend. It releases a destroyed
	// texture right away: keep it alive until the GPU is done with it.
	if (drawData->Textures != nullptr)
		for (ImTextureData *tex : *drawData->Textures)
			if (tex->Status != ImTextureStatus_OK)
			{
				if (tex->Status == ImTextureStatus_WantDestroy && tex->UnusedFrames > 0 && tex->TexID != ImTextureID_Invalid)
					retire((__bridge id<MTLTexture>)(void *)(intptr_t)tex->TexID);
				ImGui_ImplMetal_UpdateTexture(tex);
			}
	if (drawData->CmdLists.Size == 0)
		return true;
	id<MTLRenderPipelineState> pipeline = getImGuiPipeline();
	if (pipeline == nil)
		return false;
	const size_t vertexBytes = (size_t)drawData->TotalVtxCount * sizeof(ImDrawVert);
	const size_t indexBytes = (size_t)drawData->TotalIdxCount * sizeof(ImDrawIdx);
	if (vertexBytes == 0 || indexBytes == 0)
		return true;
	id<MTLBuffer> vertexBuffer = nil;
	id<MTLBuffer> indexBuffer = nil;
	NSUInteger vertexBase = 0;
	NSUInteger indexBase = 0;
	uint8_t *vertices = (uint8_t *)ringAlloc(vertexBytes, vertexBuffer, vertexBase);
	if (vertices == nullptr)
		return false;
	// (if this allocation replaces the ring, the old one stays alive and resident until this submission is done)
	uint8_t *indices = (uint8_t *)ringAlloc(indexBytes, indexBuffer, indexBase);
	if (indices == nullptr)
		return false;
	m4SetupImGuiState(drawData, pipeline, fbWidth, fbHeight);
	id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)g->screen4;
	id<MTLResidencySet> residency = (id<MTLResidencySet>)g->m4.residency;
	const ImVec2 clipOff = drawData->DisplayPos;
	const ImVec2 clipScale = drawData->FramebufferScale;
	const MTLIndexType indexType = sizeof(ImDrawIdx) == 2 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
	size_t vertexOffset = 0;
	size_t indexOffset = 0;
	for (const ImDrawList *list : drawData->CmdLists)
	{
		memcpy(vertices + vertexOffset, list->VtxBuffer.Data, (size_t)list->VtxBuffer.Size * sizeof(ImDrawVert));
		memcpy(indices + indexOffset, list->IdxBuffer.Data, (size_t)list->IdxBuffer.Size * sizeof(ImDrawIdx));
		for (int i = 0; i < list->CmdBuffer.Size; i++)
		{
			const ImDrawCmd *cmd = &list->CmdBuffer[i];
			if (cmd->UserCallback != nullptr)
			{
				if (cmd->UserCallback == ImDrawCallback_ResetRenderState)
					m4SetupImGuiState(drawData, pipeline, fbWidth, fbHeight);
				else
					cmd->UserCallback(list, cmd);
				continue;
			}
			ImVec2 clipMin((cmd->ClipRect.x - clipOff.x) * clipScale.x, (cmd->ClipRect.y - clipOff.y) * clipScale.y);
			ImVec2 clipMax((cmd->ClipRect.z - clipOff.x) * clipScale.x, (cmd->ClipRect.w - clipOff.y) * clipScale.y);
			clipMin.x = std::max(clipMin.x, 0.f);
			clipMin.y = std::max(clipMin.y, 0.f);
			clipMax.x = std::min(clipMax.x, (float)fbWidth);
			clipMax.y = std::min(clipMax.y, (float)fbHeight);
			if (clipMax.x <= clipMin.x || clipMax.y <= clipMin.y || cmd->ElemCount == 0)
				continue;
			[enc setScissorRect:(MTLScissorRect){ (NSUInteger)clipMin.x, (NSUInteger)clipMin.y,
					(NSUInteger)(clipMax.x - clipMin.x), (NSUInteger)(clipMax.y - clipMin.y) }];
			if (ImTextureID texId = cmd->GetTexID())
			{
				id<MTLTexture> texture = (__bridge id<MTLTexture>)(void *)(intptr_t)texId;
				// ImGui textures are created outside the RHI: make them resident when first used
				if (texture.heap == nil && ![residency containsAllocation:texture])
					track(texture);
				[FT4 setTexture:texture.gpuResourceID atIndex:0];
			}
			[VT4 setAddress:vertexBuffer.gpuAddress + vertexBase + vertexOffset + cmd->VtxOffset * sizeof(ImDrawVert) atIndex:0];
			[enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:cmd->ElemCount indexType:indexType
					indexBuffer:indexBuffer.gpuAddress + indexBase + indexOffset + cmd->IdxOffset * sizeof(ImDrawIdx)
					indexBufferLength:cmd->ElemCount * sizeof(ImDrawIdx)];
		}
		vertexOffset += (size_t)list->VtxBuffer.Size * sizeof(ImDrawVert);
		indexOffset += (size_t)list->IdxBuffer.Size * sizeof(ImDrawIdx);
	}
	return true;
}

bool drawImGui(ImDrawData *drawData, bool drawLast)
{
	if (!screenUsesMetal4() || drawData == nullptr)
		return false;
	bool ok = false;
	if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
		ok = m4DrawImGui(drawData, drawLast);
	return ok;
}

bool presentDrawable(void *drawablePtr, double minDuration)
{
	if (!screenUsesMetal4() || drawablePtr == nullptr)
		return false;
	if (@available(iOS 26.0, macOS 26.0, tvOS 26.0, *))
	{
		id<CAMetalDrawable> drawable = (__bridge id<CAMetalDrawable>)drawablePtr;
		// nothing drawn this frame: still clear the drawable (presenting it untouched would show garbage)
		if (!g->screenRecording && !m4BeginScreen())
			return false;
		m4EndScreenEncoder();
		m4Submit(drawable, minDuration);
		g->screenRecording = false;
		g->screenStarted = false;
		return true;
	}
	return false;
}

// ---------------------------------------------------------------------------------------------
// Per-pixel translucency
// ---------------------------------------------------------------------------------------------

static bool ensureOitResources(int width, int height)
{
	id<MTLDevice> device = MetalContext::Instance()->getDevice();
	if (g->oitPointers == nil || width > g->oitStride || height > g->oitMaxHeight)
	{
		const int stride = std::max(width, g->oitStride);
		const int maxHeight = std::max(height, g->oitMaxHeight);
		retire(g->oitPointers);
		g->oitPointers = [device newBufferWithLength:(NSUInteger)stride * maxHeight * 4 options:MTLResourceStorageModePrivate];
		if (g->oitPointers == nil)
			return false;
		track(g->oitPointers);
		g->oitStride = stride;
		g->oitMaxHeight = maxHeight;
		g->oitPointersReset = true;
	}
	if (g->oitCounter == nil)
	{
		g->oitCounter = [device newBufferWithLength:4 options:MTLResourceStorageModePrivate];
		track(g->oitCounter);
	}
	if (g->oitPixels == nil)
	{
		NSUInteger size = (NSUInteger)g->oitPixelBufferBytes;
		size = std::min(size, (NSUInteger)device.maxBufferLength);
		while (g->oitPixels == nil && size >= 32 * 1024 * 1024)
		{
			g->oitPixels = [device newBufferWithLength:size options:MTLResourceStorageModePrivate];
			if (g->oitPixels == nil)
				size /= 2;
		}
		if (g->oitPixels == nil)
			return false;
		track(g->oitPixels);
		g->oitPixelCount = (uint32_t)std::min(size / 16, (NSUInteger)0xFFFFFFF0u);
		NOTICE_LOG(RENDERER, "Metal: per-pixel mode, pixel buffer %u MB, %d layers", (unsigned)(size / (1024 * 1024)), g->perPixelLayers);
	}
	return g->oitCounter != nil;
}

static void setupEncoder(int width, int height)
{
	g->targetWidth = width;
	g->targetHeight = height;
	MTLViewport viewport = { 0.0, 0.0, (double)width, (double)height, 0.0, 1.0 };
	enc_setViewport(viewport);
	enc_setScissor((MTLScissorRect){ 0, 0, (NSUInteger)width, (NSUInteger)height });
	enc_setWinding(MTLWindingCounterClockwise);
	bindFrameState();
	g->statePipelineOk = true;
}

// kind: 0 = first geometry pass (clears depth), 1 = later geometry / depth-only pass, 2 = resolve
// What goes to memory between passes is the main cost of per-pixel mode at high resolutions (each pass
// boundary writes the attachments out of tile memory and the next pass reads them back), so only what a
// later pass needs is kept: the colour, and the depth (read by the translucent append pass and the later
// render passes). The stencil only holds the current render pass's modifier volumes: never stored.
// The resolve pass only blends into the colour and doesn't touch the depth.
static bool startOitLayoutEncoder(int kind, bool clearColor)
{
	if (encActive())
		enc_end();
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = g->oitColor;
	rp.colorAttachments[0].loadAction = kind == 0 && clearColor ? MTLLoadActionClear : MTLLoadActionLoad;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	if (kind != 2)
	{
		rp.depthAttachment.texture = g->oitDepth;
		rp.depthAttachment.loadAction = kind == 0 ? MTLLoadActionClear : MTLLoadActionLoad;
		rp.depthAttachment.clearDepth = 0.0;
		rp.depthAttachment.storeAction = MTLStoreActionStore;
		rp.stencilAttachment.texture = g->oitDepth;
		rp.stencilAttachment.loadAction = MTLLoadActionClear;
		rp.stencilAttachment.clearStencil = 0;
		rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
	}
	if (!startRenderEncoder(rp))
		return false;
	g->oitLayout = kind != 2;
	g->oitAttachmentless = false;
	setupEncoder(g->oitWidth, g->oitHeight);
	return true;
}

static bool startAttachmentlessEncoder()
{
	if (encActive())
		enc_end();
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.renderTargetWidth = g->oitWidth;
	rp.renderTargetHeight = g->oitHeight;
	rp.defaultRasterSampleCount = 1;
	if (!startRenderEncoder(rp))
		return false;
	g->oitLayout = false;
	g->oitAttachmentless = true;
	setupEncoder(g->oitWidth, g->oitHeight);
	return true;
}

// Tile memory mode: the frame's single render pass. The colour is the only thing written to memory: the depth
// and stencil, and the translucent fragments, never leave the tile memory.
static bool startTileEncoder(bool clearColor)
{
	if (encActive())
		enc_end();
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = g->oitColor;
	rp.colorAttachments[0].loadAction = clearColor ? MTLLoadActionClear : MTLLoadActionLoad;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	rp.depthAttachment.texture = g->oitDepth;
	rp.depthAttachment.loadAction = MTLLoadActionClear;
	rp.depthAttachment.clearDepth = 0.0;
	rp.depthAttachment.storeAction = MTLStoreActionDontCare;
	rp.stencilAttachment.texture = g->oitDepth;
	rp.stencilAttachment.loadAction = MTLLoadActionClear;
	rp.stencilAttachment.clearStencil = 0;
	rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
	rp.imageblockSampleLength = g->tileImageblockLength;
	rp.tileWidth = 16;	// checked against the tile memory budget by buildTilePipelines
	rp.tileHeight = 16;
	// Metal 4 aborts the app on a render pass it finds invalid. Should that happen, a marker file left behind
	// disables the tile memory mode at the next launch.
	NSURL *guard = cacheFileURL(@"tile-attempt");
	const bool firstAttempt = !g->tileGuardChecked;
	if (firstAttempt && guard != nil)
		[[NSData data] writeToURL:guard atomically:NO];
	const bool started = startRenderEncoder(rp);
	if (firstAttempt)
	{
		g->tileGuardChecked = true;
		if (guard != nil)
			[[NSFileManager defaultManager] removeItemAtURL:guard error:nil];
	}
	if (!started)
	{
		WARN_LOG(RENDERER, "Metal: tile memory render pass refused (%d bytes per pixel)", (int)g->tileImageblockLength);
		return false;
	}
	if (!g->tileSizeLogged)
	{
		NOTICE_LOG(RENDERER, "Metal: tile memory render pass started (16 x 16 tiles)");
		g->tileSizeLogged = true;
	}
	g->oitLayout = true;
	g->oitAttachmentless = false;
	setupEncoder(g->oitWidth, g->oitHeight);
	return true;
}

// Tile memory mode, start of each render pass: no translucent fragments, no modifier volume in the stencil
static void tileClear()
{
	enc_setScissor((MTLScissorRect){ 0, 0, (NSUInteger)g->oitWidth, (NSUInteger)g->oitHeight });
	enc_setPipeline(g->tileClearPipeline);
	enc_setDepthStencil(g->tileClearState);
	enc_setStencilRef(0);
	enc_setCull(MTLCullModeNone);
	g->statePipelineOk = false;
	g->draws++;
	enc_draw(MTLPrimitiveTypeTriangle, 0, 3);
}

bool oitBeginFrame(Handle rttTarget, int width, int height, bool clearColor, bool tileMemory)
{
	MetalContext *ctx = MetalContext::Instance();
	if (g == nullptr || ctx == nullptr || width < 1 || height < 1)
		return false;
	endGameFrame();
	id<MTLDevice> device = ctx->getDevice();
	if (rttTarget != nullptr)
	{
		g->oitColor = (__bridge id<MTLTexture>)rttTarget;
		if (g->rttDepth == nil || (int)g->rttDepth.width != width || (int)g->rttDepth.height != height)
		{
			MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kDepthStencilFormat
					width:width height:height mipmapped:NO];
			dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;	// per-pixel mode reads the depth
			dd.storageMode = MTLStorageModePrivate;
			retire(g->rttDepth);
			g->rttDepth = [device newTextureWithDescriptor:dd];
			if (g->rttDepth == nil)
				return false;
			track(g->rttDepth);
		}
		g->oitDepth = g->rttDepth;
		g->currentIsRtt = true;
		clearColor = true;
	}
	else
	{
		if (g->gameColor == nil || g->gameWidth != width || g->gameHeight != height)
		{
			if (!createGameTargets(width, height))
				return false;
			clearColor = true;
		}
		g->oitColor = g->gameColor;
		g->oitDepth = g->gameDepth;
		g->currentIsRtt = false;
	}
	g->tileOit = tileMemory && initModVols() && g->tileOitSupported;
	if (!g->tileLogged || tileMemory != g->tileOit)
	{
		if (!g->tileLogged)
			NOTICE_LOG(RENDERER, "Metal: per-pixel mode in %s", g->tileOit ? "tile memory, 4 layers" : "device memory");
		g->tileLogged = true;
	}
	if (!g->tileOit && !ensureOitResources(width, height))
	{
		ERROR_LOG(RENDERER, "Metal: can't allocate the per-pixel buffers");
		return false;
	}
	g->oitWidth = width;
	g->oitHeight = height;
	g->frameStart = std::chrono::steady_clock::now();
	if (!beginCommandBuffer())
		return false;
	flushMipmaps();
	if (g->tileOit)
	{
		// the overflow counters of this frame
		int statSlot;
		if (g->useM4)
			statSlot = g->m4.slot;
		else {
			// classic Metal: no per-frame completion here, reuse the buffers in turn (approximate counts)
			statSlot = g->tileStatsClassic = (g->tileStatsClassic + 1) % kInFlight;
			tileHarvest(statSlot);
		}
		if (g->tileStatsBuf[statSlot] == nil)
		{
			g->tileStatsBuf[statSlot] = [MetalContext::Instance()->getDevice() newBufferWithLength:16 options:MTLResourceStorageModeShared];
			if (g->tileStatsBuf[statSlot] != nil) {
				memset(g->tileStatsBuf[statSlot].contents, 0, 16);
				track(g->tileStatsBuf[statSlot]);
			}
		}
		g->tileStatsCur = g->tileStatsBuf[statSlot];
		g->tileStatsUsed[statSlot] = g->tileStatsCur != nil;
		g->tileFrames++;
		g->oitActive = true;
		if (startTileEncoder(clearColor))
		{
			tileClear();
			return true;
		}
		// The device refused the render pass: device memory mode from now on
		WARN_LOG(RENDERER, "Metal: per-pixel mode in tile memory refused by the device, using device memory");
		g->tileOit = false;
		g->tileOitSupported = false;
		g->oitActive = false;
		if (!ensureOitResources(width, height))
		{
			endGameFrame();
			return false;
		}
	}
	if (g->oitPointersReset)
	{
		encodeFillBuffer(g->oitPointers, NSMakeRange(0, g->oitPointers.length), 0xFF);
		g->oitPointersReset = false;
	}
	g->oitActive = true;
	if (!startOitLayoutEncoder(0, clearColor))
	{
		endGameFrame();
		return false;
	}
	return true;
}

bool oitFrameActive() {
	return g != nullptr && g->oitActive && encActive();
}

void oitBeginGeometryPass()
{
	if (g == nullptr || !g->oitActive)
		return;
	if (g->tileOit)
	{
		// same render pass: just a new start for the fragments and the stencil
		tileClear();
		return;
	}
	startOitLayoutEncoder(1, false);
}

void oitBeginAppendPass()
{
	if (g == nullptr || !g->oitActive)
		return;
	if (g->tileOit)
		return;		// the fragments go to the tile memory of the current pass
	if (encActive())
		enc_end();
	encodeFillBuffer(g->oitCounter, NSMakeRange(0, 4), 0);
	startAttachmentlessEncoder();
}

void setTileMerge(bool enabled)
{
	if (g != nullptr)
		g->tileMergeEnabled = enabled;
}

void oitAppendBarrier()
{
	// A new encoder: Metal orders the buffer writes of consecutive encoders
	// (tile memory: the raster order groups already order the accesses of consecutive draws)
	if (g != nullptr && g->oitActive && g->oitAttachmentless && !g->tileOit)
		startAttachmentlessEncoder();
}

void oitUploadPolyParams(const uint32_t *data, size_t words)
{
	if (g == nullptr)
		return;
	static const uint32_t empty[2] = { 0, 0xFFFFFFFFu };
	if (words == 0) {
		data = empty;
		words = 2;
	}
	g->trParamsOffset = 0;
	if (g->useM4) {
		id<MTLBuffer> buffer = nil;
		void *dst = ringAlloc(words * 4, buffer, g->trParamsOffset);
		if (dst != nullptr) memcpy(dst, data, words * 4);
		g->oitTrParams = dst != nullptr ? buffer : nil;
	}
	else
		g->oitTrParams = [MetalContext::Instance()->getDevice() newBufferWithBytes:data length:words * 4 options:MTLResourceStorageModeShared];
	if (encActive() && g->oitTrParams != nil)
		enc_setFragmentBuffer(g->oitTrParams, g->trParamsOffset, 7);
}

void setPolyNumber(int polyNumber)
{
	if (gameFrameActive())
		enc_setVertexBytes(&polyNumber, sizeof(polyNumber), 3);
}

static id<MTLRenderPipelineState> getTrModVolPipeline(int mode, bool naomi2)
{
	if (!initModVols())
		return nil;
	return g->trModVolPipelines[mode + (naomi2 ? 4 : 0)];
}

void drawTrModVol(ModVolMode mode, int cullMode, uint32_t firstTriangle, uint32_t triangleCount, bool naomi2)
{
	if (!gameFrameActive() || !(g->oitAttachmentless || g->tileOit) || g->modVolBuffer == nil || triangleCount == 0)
		return;
	if ((size_t)(firstTriangle + triangleCount) * 36 > g->modVolLength)
		return;
	id<MTLRenderPipelineState> pipeline = g->tileOit ? g->tileTrModVolPipelines[(int)mode + (naomi2 ? 4 : 0)]
			: getTrModVolPipeline((int)mode, naomi2);
	if (pipeline == nil)
		return;
	enc_setPipeline(pipeline);
	if (g->tileOit)
		enc_setDepthStencil(g->disabledDepthState);	// the shader compares with each fragment's depth
	enc_setCull(cullMode == 3 ? MTLCullModeBack : cullMode == 2 ? MTLCullModeFront : MTLCullModeNone);
	g->statePipelineOk = false;
	g->draws++;
	enc_draw(MTLPrimitiveTypeTriangle, firstTriangle * 3, triangleCount * 3);
}

void oitResolve(bool dithering)
{
	if (g == nullptr || !g->oitActive)
		return;
	const int idx = dithering ? 1 : 0;
	if (g->tileOit)
	{
		// same render pass: blends the tile memory fragments into the colour, and empties the lists
		if (g->tileResolvePipelines[idx] == nil)
			return;
		enc_setScissor((MTLScissorRect){ 0, 0, (NSUInteger)g->oitWidth, (NSUInteger)g->oitHeight });
		enc_setPipeline(g->tileResolvePipelines[idx]);
		enc_setDepthStencil(g->disabledDepthState);
		enc_setCull(MTLCullModeNone);
		g->statePipelineOk = false;
		g->draws++;
		enc_draw(MTLPrimitiveTypeTriangle, 0, 3);
		return;
	}
	initModVols();
	if (g->resolvePipelines[idx] == nil)
		return;
	if (!startOitLayoutEncoder(2, false))
		return;
	enc_setPipeline(g->resolvePipelines[idx]);
	enc_setCull(MTLCullModeNone);
	g->statePipelineOk = false;
	g->draws++;
	enc_draw(MTLPrimitiveTypeTriangle, 0, 3);
}

}	// namespace metal

