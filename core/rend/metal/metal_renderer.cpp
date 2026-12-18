/*
	Native Metal renderer for Flycast.
	GPL-2.0-or-later, see metal_context.h

	Phase 1: backend plumbing (context, ImGui driver, frame presentation, MSL library
	compilation with function constants). Game geometry is parsed (TA) but not drawn yet.

	Plain C++ on purpose (see metal_bridge.h).
*/
#include "metal_bridge.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/pvr/ta.h"
#include "hw/pvr/ta_ctx.h"
#include "wsi/context.h"
#include "ui/gui.h"
#include "ui/imgui_driver.h"
#include "imgui.h"
#include "log/Log.h"

class MetalRenderer final : public Renderer
{
public:
	bool Init() override
	{
		NOTICE_LOG(RENDERER, "MetalRenderer::Init");
		return metal::initShaders();
	}

	void Term() override
	{
		metal::termShaders();
		rendContext = nullptr;
	}

	void Process(TA_context *ctx) override
	{
		rendContext = &ctx->rend;
		if (!ctx->rend.isRTT)
			clearLastFrame = false;
		if (!ctx->rend.isRTT && ctx->rend.swapInterval > 0 && GraphicsContext::Instance() != nullptr)
			GraphicsContext::Instance()->setSwapInterval(ctx->rend.swapInterval);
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
		// Distinct dark purple so it is obvious the Metal backend is presenting while the game pass is not ported yet
		if (!metal::beginGameFrame(0.08, 0.0, 0.15, 1.0))
			return false;
		if (!presentLogged) {
			NOTICE_LOG(RENDERER, "MetalRenderer: first game frame presented");
			presentLogged = true;
		}
		gui_draw_osd();
		imguiDriver->renderDrawData(ImGui::GetDrawData(), false);
		return true;
	}

private:
	rend_context *rendContext = nullptr;
	bool presentLogged = false;
};

Renderer *rend_Metal() {
	return new MetalRenderer();
}
