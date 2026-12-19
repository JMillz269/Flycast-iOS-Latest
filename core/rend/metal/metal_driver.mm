/*
	ImGui driver on top of the native Metal context.
	GPL-2.0-or-later, see metal_context.h
*/
#include "metal_driver.h"
#include "metal_rhi.h"
#include "metal_context.h"
#include "imgui_impl_metal.h"

MetalDriver::MetalDriver()
{
	MetalContext *ctx = MetalContext::Instance();
	if (!ImGui_ImplMetal_Init(ctx->getDevice()))
		throw FlycastException("Metal ImGui initialization failed");
}

MetalDriver::~MetalDriver()
{
	releaseTextures();
	ImGui_ImplMetal_Shutdown();
}

void MetalDriver::releaseTextures()
{
	// released once the GPU is done with them (Metal 4 command buffers don't retain)
	for (auto& [name, id] : textures)
		metal::releaseHandle((metal::Handle)(uintptr_t)id);
	textures.clear();
}

void MetalDriver::reset()
{
	ImGuiDriver::reset();
	releaseTextures();
}

void MetalDriver::newFrame()
{
	MetalContext *ctx = MetalContext::Instance();
	// The ImGui Metal backend needs the drawable's pixel format to build its pipeline
	frameReady = ctx->beginFrame();
	if (frameReady)
		ImGui_ImplMetal_NewFrame(ctx->getRenderPassDescriptor());
}

void MetalDriver::renderDrawData(ImDrawData *drawData, bool gui_open)
{
	MetalContext *ctx = MetalContext::Instance();
	if (!frameReady || !ctx->isFrameActive())
		return;
	if (metal::screenUsesMetal4())
	{
		metal::drawImGui(drawData, gui_open);
		return;
	}
	id<MTLRenderCommandEncoder> encoder = ctx->beginRenderPass();
	if (encoder == nil)
		return;
	if (gui_open)
		metal::drawLastFrame();
	ImGui_ImplMetal_RenderDrawData(drawData, ctx->getCommandBuffer(), encoder);
	ctx->endRenderPass();
}

void MetalDriver::present()
{
	MetalContext::Instance()->present();
	frameReady = false;
}

ImTextureID MetalDriver::getTexture(const std::string& name)
{
	auto it = textures.find(name);
	if (it != textures.end())
		return it->second;
	return ImTextureID{};
}

ImTextureID MetalDriver::updateTexture(const std::string& name, const u8 *data, int width, int height, bool nearestSampling)
{
	// TODO nearestSampling: the ImGui Metal backend uses a single linear sampler
	MetalContext *ctx = MetalContext::Instance();
	MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
																					width:width
																				   height:height
																				mipmapped:NO];
	desc.usage = MTLTextureUsageShaderRead;
	id<MTLTexture> texture = [ctx->getDevice() newTextureWithDescriptor:desc];
	if (texture == nil)
		return ImTextureID{};
	[texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
			   mipmapLevel:0
				 withBytes:data
			   bytesPerRow:(NSUInteger)width * 4];

	deleteTexture(name);
	ImTextureID id = (ImTextureID)(uintptr_t)CFBridgingRetain(texture);
	textures[name] = id;
	return id;
}

void MetalDriver::deleteTexture(const std::string& name)
{
	auto it = textures.find(name);
	if (it != textures.end())
	{
		// released once the GPU is done with it
		metal::releaseHandle((metal::Handle)(uintptr_t)it->second);
		textures.erase(it);
	}
}
