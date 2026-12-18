/*
	Native Metal graphics context for Flycast (iOS / macOS).
	GPL-2.0-or-later, see metal_context.h
*/
#include "metal_context.h"
#include "metal_driver.h"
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

	INFO_LOG(RENDERER, "Metal device: %s, drawable %d x %d", [device.name UTF8String], width, height);

	imguiDriver.reset();
	imguiDriver = std::unique_ptr<ImGuiDriver>(new MetalDriver());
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
	if (size.width > 0 && size.height > 0)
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
	if (commandBuffer != nil)
		return true;
	updateSize();
	@autoreleasepool {
		drawable = [layer nextDrawable];
		if (drawable == nil)
			return false;
		commandBuffer = [queue commandBuffer];
		if (commandBuffer == nil) {
			drawable = nil;
			return false;
		}
		passDescriptor.colorAttachments[0].texture = drawable.texture;
	}
	return true;
}

id<MTLRenderCommandEncoder> MetalContext::beginRenderPass(MTLClearColor clearColor)
{
	if (encoder != nil)
		return encoder;
	if (!beginFrame())
		return nil;
	passDescriptor.colorAttachments[0].clearColor = clearColor;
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
	if (commandBuffer == nil)
		return;
	endRenderPass();
	[commandBuffer presentDrawable:drawable];
	[commandBuffer commit];
	commandBuffer = nil;
	drawable = nil;
}
