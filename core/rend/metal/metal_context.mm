/*
	Native Metal graphics context for Flycast (iOS / macOS).
	GPL-2.0-or-later, see metal_context.h
*/
#include "metal_context.h"
#include "metal_driver.h"
#include "metal_rhi.h"
#include "cfg/option.h"
#include "ui/gui.h"
#include "ui/imgui_driver.h"
#include "log/Log.h"
#include "emulator.h"

void createMetalContext(void *window, void *display)
{
	MetalContext::Create(window);
}

void MetalContext::Create(void *window)
{
	// the constructor registers the instance in GraphicsContext
	new MetalContext(window);
}

MetalContext *MetalContext::Instance() {
	return dynamic_cast<MetalContext *>(GraphicsContext::Instance());
}

MetalContext::MetalContext(void *window) : GraphicsContext(window)
{
	layer = (__bridge CAMetalLayer *)window;
	if (layer == nil || ![layer isKindOfClass:[CAMetalLayer class]])
		throw FlycastException("Metal: no CAMetalLayer to render to");

	device = MTLCreateSystemDefaultDevice();
	if (device == nil)
		throw FlycastException("Metal: no Metal device available");
	queue = [device newCommandQueue];
	if (queue == nil)
		throw FlycastException("Metal: cannot create command queue");

	layer.device = device;
	layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
	layer.framebufferOnly = YES;
	layer.maximumDrawableCount = 3;

	passDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
	passDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
	passDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;

	updateSize();

	NOTICE_LOG(RENDERER, "Metal context created: device %s, drawable %d x %d (layer %.0f x %.0f, display %d x %d)",
			[device.name UTF8String], width, height, layer.drawableSize.width, layer.drawableSize.height,
			settings.display.width, settings.display.height);

	imguiDriver.reset();
	imguiDriver = std::unique_ptr<ImGuiDriver>(new MetalDriver());
	NOTICE_LOG(RENDERER, "Metal ImGui driver ready");
}

MetalContext::~MetalContext()
{
	endRenderPass();
	if (commandBuffer != nil)
		[commandBuffer commit];
	commandBuffer = nil;
	drawable = nil;
	imguiDriver.reset();
	passDescriptor = nil;
	queue = nil;
	layer.device = nil;
	device = nil;
	layer = nil;
}

std::string MetalContext::getDriverVersion() {
	return std::string([device.name UTF8String]);
}

void MetalContext::updateSize()
{
	CGSize size = layer.drawableSize;
	// A CAMetalLayer that hasn't been laid out yet (empty bounds, e.g. its view was just re-added to the
	// hierarchy) reports 1 x 1. Never feed that to the display size: keep the native size and size the layer ourselves.
	if (size.width <= 1 || size.height <= 1)
	{
		if (settings.display.width > 1 && settings.display.height > 1)
		{
			layer.drawableSize = CGSizeMake(settings.display.width, settings.display.height);
			size = layer.drawableSize;
		}
	}
	if (size.width > 1 && size.height > 1)
	{
		width = (int)size.width;
		height = (int)size.height;
		// same convention as the Vulkan swapchain: the display size follows the drawable
		settings.display.width = width;
		settings.display.height = height;
	}
}

void MetalContext::resize() {
	updateSize();
}

bool MetalContext::beginFrame()
{
	if (drawable != nil)
		return true;
	updateSize();
	@autoreleasepool {
		const CFTimeInterval waitStart = CACurrentMediaTime();
		drawable = [layer nextDrawable];
		const double waitMs = (CACurrentMediaTime() - waitStart) * 1000.0;
		statWaitMs += waitMs;
		pacingWait += waitMs / 1000.0;
		if (waitMs > statMaxWaitMs)
			statMaxWaitMs = waitMs;
		if (drawable == nil)
		{
			static bool logged;
			if (!logged) {
				WARN_LOG(RENDERER, "Metal: nextDrawable returned nil (layer %.0f x %.0f)", layer.drawableSize.width, layer.drawableSize.height);
				logged = true;
			}
			return false;
		}
		// With the Metal 4 queue, the screen is rendered there and the classic queue isn't used
		if (!metal::screenUsesMetal4())
		{
			commandBuffer = [queue commandBuffer];
			if (commandBuffer == nil) {
				drawable = nil;
				return false;
			}
		}
		passDescriptor.colorAttachments[0].texture = drawable.texture;
		waitedGameValue = 0;
	}
	return true;
}

id<MTLSharedEvent> MetalContext::getPresentEvent()
{
	if (presentEvent == nil)
		presentEvent = [device newSharedEvent];
	return presentEvent;
}

id<MTLRenderCommandEncoder> MetalContext::beginRenderPass(MTLClearColor clearColor)
{
	if (encoder != nil)
		return encoder;
	if (!beginFrame())
		return nil;
	if (commandBuffer == nil)
	{
		// the frame started in Metal 4 mode, which has ended since
		commandBuffer = [queue commandBuffer];
		if (commandBuffer == nil)
			return nil;
	}
	passDescriptor.colorAttachments[0].clearColor = clearColor;
	// Wait for the latest Metal 4 game frame (set after this command buffer may have been created)
	if (gameEvent != nil && gameValue > waitedGameValue) {
		[commandBuffer encodeWaitForEvent:gameEvent value:gameValue];
		waitedGameValue = gameValue;
	}
	encoder = [commandBuffer renderCommandEncoderWithDescriptor:passDescriptor];
	return encoder;
}

void MetalContext::endRenderPass()
{
	if (encoder != nil) {
		[encoder endEncoding];
		encoder = nil;
	}
}

void MetalContext::present()
{
	if (drawable == nil)
		return;
	const double minDuration = pacingDuration();
	if (commandBuffer == nil && metal::presentDrawable((__bridge void *)drawable, minDuration))
	{
		// rendered and presented by the Metal 4 queue
	}
	else
	{
		if (commandBuffer == nil)
			commandBuffer = [queue commandBuffer];
		if (commandBuffer == nil)
			return;
		endRenderPass();
		if (minDuration > 0)
			[commandBuffer presentDrawable:drawable afterMinimumDuration:minDuration];
		else
			[commandBuffer presentDrawable:drawable];
		if (presentEvent != nil)
			[commandBuffer encodeSignalEvent:presentEvent value:++presentValue];
		[commandBuffer commit];
		commandBuffer = nil;
	}
	drawable = nil;
	// don't keep the drawable's texture alive until the next frame: it holds the drawable back from the pool
	passDescriptor.colorAttachments[0].texture = nil;
	const double now = CACurrentMediaTime() * 1000.0;
	if (statPresents == 0)
		statFirstPresent = now;
	statLastPresent = now;
	statPresents++;
}

// Frame pacing. Only new frames are presented, so a game running at 30 fps (Sonic Adventure 2's cutscenes)
// presents every other display refresh, but not exactly: a frame that's a little late is shown one refresh
// late and the next one early (50 ms, then 17 ms), which looks like stutter. When the presents come at about
// 30 per second, each frame is kept on screen at least two refreshes (slightly less than 1/30 s, so that it
// lands on the second refresh), which evens them out at the cost of up to one frame of latency.
double MetalContext::pacingDuration()
{
	const double now = CACurrentMediaTime();
	if (pacingLast > 0)
	{
		// The game's own frame interval: without the time spent waiting for a drawable, which the pacing
		// itself causes (otherwise, once on, the pacing would hold a 60 fps game at 30 fps for good)
		const double interval = std::max(0.0, now - pacingLast - pacingWait);
		if (now - pacingLast < 0.25)	// longer: a pause, loading or the menu
			pacingAvg = pacingAvg == 0 ? interval : pacingAvg * 0.9 + interval * 0.1;
	}
	pacingLast = now;
	pacingWait = 0;
	// with some hysteresis
	if (!pacing30 && pacingAvg > 0.028 && pacingAvg < 0.045)
		pacing30 = true;
	else if (pacing30 && (pacingAvg < 0.024 || pacingAvg > 0.055))
		pacing30 = false;
	if (pacing30 != pacingLogged30) {
		NOTICE_LOG(RENDERER, "Metal: 30 fps frame pacing %s (frame interval %.1f ms)", pacing30 ? "on" : "off", pacingAvg * 1000.0);
		pacingLogged30 = pacing30;
	}
	return pacing30 ? 1.0 / 30.0 - 0.004 : 0.0;
}

void MetalContext::takeStats(double& drawableWaitMs, double& maxWaitMs, int& presents, double& wallMs)
{
	drawableWaitMs = statWaitMs;
	maxWaitMs = statMaxWaitMs;
	presents = statPresents;
	wallMs = statPresents > 1 ? statLastPresent - statFirstPresent : 0;
	statWaitMs = statMaxWaitMs = 0;
	statPresents = 0;
}
