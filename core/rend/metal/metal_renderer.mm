/*
	Native Metal renderer for Flycast.
	GPL-2.0-or-later, see metal_context.h

	Phase 1: backend plumbing (context, ImGui driver, frame presentation, MSL library
	compilation with function constants). Game geometry is parsed (TA) but not drawn yet.
*/
#include "metal_context.h"
#include "metal_shaders.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/pvr/ta.h"
#include "hw/pvr/ta_ctx.h"
#include "ui/gui.h"
#include "ui/imgui_driver.h"
#include "imgui.h"
#include "log/Log.h"

class MetalRenderer final : public Renderer
{
public:
	bool Init() override
	{
		MetalContext *ctx = MetalContext::Instance();
		if (ctx == nullptr)
			return false;
		NSError *error = nil;
		quadLibrary = [ctx->getDevice() newLibraryWithSource:[NSString stringWithUTF8String:kQuadShaderSource]
													 options:nil
													   error:&error];
		if (quadLibrary == nil) {
			ERROR_LOG(RENDERER, "Metal: MSL compilation failed: %s", [[error localizedDescription] UTF8String]);
			return false;
		}
		// Make sure the function-constant specialization path works
		MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
		bool ignoreAlpha = false;
		[constants setConstantValue:&ignoreAlpha type:MTLDataTypeBool atIndex:0];
		id<MTLFunction> fragment = [quadLibrary newFunctionWithName:@"quadFragment" constantValues:constants error:&error];
		if (fragment == nil) {
			ERROR_LOG(RENDERER, "Metal: function specialization failed: %s", [[error localizedDescription] UTF8String]);
			return false;
		}
		return true;
	}

	void Term() override
	{
		quadLibrary = nil;
		rendContext = nullptr;
	}

	void Process(TA_context *ctx) override
	{
		rendContext = &ctx->rend;
		if (!ctx->rend.isRTT)
			clearLastFrame = false;
		if (!ctx->rend.isRTT && ctx->rend.swapInterval > 0)
			MetalContext::Instance()->setSwapInterval(ctx->rend.swapInterval);
		resetTextureCache = false;
		ta_parse(ctx, true);
	}

	bool Render() override {
		// TODO: draw the opaque / punch-through / translucent passes
		return !rendContext->isRTT;
	}

	void RenderFramebuffer(const FramebufferInfo& info) override {
		// TODO: present the emulated framebuffer (EmulateFramebuffer / 2D screens)
		rendContext = nullptr;
	}

	bool RenderLastFrame() override {
		return !clearLastFrame;
	}

	bool Present() override
	{
		if (clearLastFrame)
			return false;
		MetalContext *ctx = MetalContext::Instance();
		// Distinct dark purple so it is obvious the Metal backend is presenting while the game pass is not ported yet
		if (ctx == nullptr || ctx->beginRenderPass(MTLClearColorMake(0.08, 0.0, 0.15, 1.0)) == nil)
			return false;
		gui_draw_osd();
		imguiDriver->renderDrawData(ImGui::GetDrawData(), false);
		return true;
	}

private:
	id<MTLLibrary> quadLibrary = nil;
	rend_context *rendContext = nullptr;
};

Renderer *rend_Metal() {
	return new MetalRenderer();
}
