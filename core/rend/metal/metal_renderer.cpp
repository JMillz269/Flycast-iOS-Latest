/*
	Native Metal renderer for Flycast.
	GPL-2.0-or-later, see metal_context.h

	Phase 2: opaque, punch-through and translucent lists (sorted and unsorted) with textures, GPU palettes,
	fog, alpha test and dithering, drawn into an offscreen target that is presented through an
	aspect-ratio-correct quad. 2D framebuffer screens (RenderFramebuffer) are presented the same way.

	Not ported yet: render-to-texture, modifier volumes, framebuffer write-back (EmulateFramebuffer),
	Naomi 2 and per-pixel sorting.

	Plain C++ on purpose (see metal_rhi.h): everything touching Metal goes through metal_rhi.h.
*/
#include "metal_rhi.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/pvr/ta.h"
#include "hw/pvr/ta_ctx.h"
#include "hw/pvr/pvr_regs.h"
#include "rend/TexCache.h"
#include "rend/texconv.h"
#include "rend/transform_matrix.h"
#include "rend/sorter.h"
#include "hw/pvr/pvr_mem.h"
#include "cfg/option.h"
#include "wsi/context.h"
#include "ui/gui.h"
#include "ui/imgui_driver.h"
#include "imgui.h"
#include "log/Log.h"

#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

static_assert(sizeof(Vertex) == metal::kVertexStride, "Vertex layout changed, update the Metal vertex descriptor");
static_assert(offsetof(Vertex, nx) == 44, "Vertex layout changed, update the Naomi 2 vertex descriptor");
static_assert(sizeof(N2LightModel) == metal::kN2LightModelSize, "N2LightModel layout changed, update the MSL struct");

// ---------------------------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------------------------

class MetalTexture final : public BaseTextureCacheData
{
public:
	MetalTexture(TSP tsp = {}, TCW tcw = {}, int area = 0) : BaseTextureCacheData(tsp, tcw, area) {}
	MetalTexture(MetalTexture&& other) : BaseTextureCacheData(std::move(other)) {
		std::swap(handle, other.handle);
		std::swap(renderTarget, other.renderTarget);
		std::swap(rtWidth, other.rtWidth);
		std::swap(rtHeight, other.rtHeight);
	}
	~MetalTexture() override {
		metal::releaseHandle(handle);
	}

	void UploadToGPU(int width, int height, const u8 *data, bool mipmapped, bool mipmapsIncluded = false) override;
	std::string GetId() override {
		char s[24];
		snprintf(s, sizeof(s), "%p", (void *)this);
		return s;
	}
	// 16-bit formats are decoded to RGBA8 by the texture converter. 8-bit (GPU palette index) textures
	// must stay 8-bit: forcing them to 32 bits bakes the palette in, but the shader still treats them as indices.
	bool Force32BitTexture(TextureType type) const override {
		return type == TextureType::_5551 || type == TextureType::_565 || type == TextureType::_4444;
	}
	bool Delete() override {
		metal::releaseHandle(handle);
		handle = nullptr;
		return BaseTextureCacheData::Delete();
	}
	metal::Handle getHandle() const { return handle; }

	// Turns this texture into a render target of the given size (render to texture)
	metal::Handle getRenderTarget(int width, int height)
	{
		if (handle == nullptr || !renderTarget || rtWidth != width || rtHeight != height)
		{
			metal::Handle newHandle = metal::createRenderTexture(width, height);
			if (newHandle == nullptr)
				return nullptr;
			metal::releaseHandle(handle);
			handle = newHandle;
			renderTarget = true;
			rtWidth = width;
			rtHeight = height;
		}
		return handle;
	}

private:
	metal::Handle handle = nullptr;
	bool renderTarget = false;
	int rtWidth = 0;
	int rtHeight = 0;
};

void MetalTexture::UploadToGPU(int width, int height, const u8 *data, bool mipmapped, bool mipmapsIncluded)
{
	if (width <= 0 || height <= 0 || data == nullptr)
		return;
	int levels = 1;
	if ((mipmapped || mipmapsIncluded) && width == height)
	{
		for (int m = width; m > 1; m >>= 1)
			levels++;
	}
	else
		mipmapsIncluded = false;

	int bpp = tex_type == TextureType::_8 ? 1 : 4;
	metal::TexFormat format = tex_type == TextureType::_8 ? metal::TexFormat::R8 : metal::TexFormat::RGBA8;

	// Safety net: 16-bit data (not expected since Force32BitTexture is true)
	std::vector<u32> converted;
	if (tex_type == TextureType::_5551 || tex_type == TextureType::_565 || tex_type == TextureType::_4444)
	{
		size_t count = 0;
		if (mipmapsIncluded)
			for (int i = 0; i < levels; i++)
				count += (size_t)1 << (2 * i);
		else
			count = (size_t)width * height;
		converted.resize(count);
		const u16 *src = (const u16 *)data;
		for (size_t i = 0; i < count; i++)
		{
			const u32 p = src[i];
			u32 r, g, b, a;
			switch (tex_type)
			{
			case TextureType::_5551:
				r = (p >> 11) & 0x1f; g = (p >> 6) & 0x1f; b = (p >> 1) & 0x1f; a = (p & 1) ? 255 : 0;
				r = (r << 3) | (r >> 2); g = (g << 3) | (g >> 2); b = (b << 3) | (b >> 2);
				break;
			case TextureType::_565:
				r = (p >> 11) & 0x1f; g = (p >> 5) & 0x3f; b = p & 0x1f; a = 255;
				r = (r << 3) | (r >> 2); g = (g << 2) | (g >> 4); b = (b << 3) | (b >> 2);
				break;
			default:
				r = (p >> 12) & 0xf; g = (p >> 8) & 0xf; b = (p >> 4) & 0xf; a = p & 0xf;
				r *= 17; g *= 17; b *= 17; a *= 17;
				break;
			}
			converted[i] = r | (g << 8) | (b << 16) | (a << 24);
		}
		data = (const u8 *)converted.data();
		bpp = 4;
		format = metal::TexFormat::RGBA8;
	}

	metal::Handle newHandle = metal::createTexture(width, height, levels, format);
	if (newHandle == nullptr)
		return;
	if (mipmapsIncluded && levels > 1)
	{
		// levels are stored smallest first: 1x1, 2x2, ... width x width
		const u8 *src = data;
		for (int i = 0; i < levels; i++)
		{
			const int dim = 1 << i;
			metal::uploadTextureLevel(newHandle, levels - 1 - i, dim, dim, src, (size_t)dim * bpp);
			src += (size_t)dim * dim * bpp;
		}
	}
	else
	{
		metal::uploadTextureLevel(newHandle, 0, width, height, data, (size_t)width * bpp);
		if (levels > 1)
			metal::generateMipmaps(newHandle);
	}
	// the old texture stays alive as long as in-flight command buffers reference it
	metal::releaseHandle(handle);
	handle = newHandle;
	renderTarget = false;
}

class MetalTextureCache final : public BaseTextureCache<MetalTexture>
{
public:
	MetalTextureCache() {
		MetalTexture::SetDirectXColorOrder(false);
	}
	void Cleanup() {
		CollectCleanup();
	}
};

// ---------------------------------------------------------------------------------------------
// Drawer
// ---------------------------------------------------------------------------------------------

// Per-pixel mode variants of a polygon draw
struct PolyVariant
{
	int oitPass = -1;		// -1 = normal renderer, 0 = depth/stencil, 1 = colour, 2 = translucent append
	bool area1 = false;		// two-volume polygon, inside a modifier volume: second parameters
	bool shadowed = false;	// inside a modifier volume: darken
	int stencilTest = 0;	// 3 = only pixels inside a volume, 4 = only outside
	bool afterPrepass = false;	// colour pass over the depth written by the depth pass
};

class MetalDrawer
{
public:
	// Draws the whole frame into the game render target. Returns false if nothing could be drawn.
	// rttTarget: render into this texture (render to texture) instead of the game render target
	bool draw(rend_context *ctx, metal::Handle fogTexture, metal::Handle paletteTexture, metal::Handle rttTarget = nullptr)
	{
		rendContext = ctx;
		if (config::RendererType == RenderType::Metal_OIT)
			return drawOit(ctx, fogTexture, paletteTexture, rttTarget);
		const int width = ctx->framebufferWidth;
		const int height = ctx->framebufferHeight;
		const bool started = rttTarget != nullptr
				? metal::beginTextureFrame(rttTarget, width, height)
				: metal::beginGameFrame(width, height, ctx->clearFramebuffer);
		if (!started)
			return false;

		dithering = config::EmulateFramebuffer && ctx->fb_W_CTRL.fb_dither && ctx->fb_W_CTRL.fb_packmode <= 3;
		metal::FragmentUniforms frag = makeFragmentUniforms();

		matrices.CalcMatrices(ctx, width, height);
		const Rect scissor = matrices.getBaseScissor();
		baseScissor = scissor;

		// Metal flat shading uses the first vertex
		setFirstProvokingVertex(*ctx);

		metal::VertexUniforms vtx;
		memcpy(vtx.ndcMat, glm::value_ptr(matrices.GetNormalMatrix()), sizeof(vtx.ndcMat));

		metal::uploadGeometry(ctx->verts.data(), ctx->verts.size() * sizeof(Vertex),
				ctx->idx.data(), ctx->idx.size() * sizeof(u32));
		if (config::ModifierVolumes && !ctx->modtrig.empty())
			metal::uploadModVolGeometry(ctx->modtrig.data(), ctx->modtrig.size() * sizeof(ModTriangle));
		uploadN2LightModels(*ctx);
		metal::setFrameUniforms(vtx, frag, fogTexture, paletteTexture);
		metal::setScissor(baseScissor.origin.x, baseScissor.origin.y, baseScissor.size.x, baseScissor.size.y);

		RenderPass previous{};
		for (size_t i = 0; i < ctx->render_passes.size(); i++)
		{
			const RenderPass& current = ctx->render_passes[i];
			drawList(ListType_Opaque, false, ctx->global_param_op, previous.op_count, current.op_count);
			drawList(ListType_Punch_Through, false, ctx->global_param_pt, previous.pt_count, current.pt_count);
			drawModVols(previous.mvo_count, current.mvo_count - previous.mvo_count);
			if (current.autosort)
			{
				if (!config::PerStripSorting)
					drawSorted(previous.sorted_tr_count, current.sorted_tr_count, i + 1 < ctx->render_passes.size());
				else
					drawList(ListType_Translucent, true, ctx->global_param_tr, previous.tr_count, current.tr_count);
			}
			else
				drawList(ListType_Translucent, false, ctx->global_param_tr, previous.tr_count, current.tr_count);
			previous = current;
		}
		metal::endGameFrame();
		rendContext = nullptr;
		return true;
	}

private:
	metal::FragmentUniforms makeFragmentUniforms()
	{
		metal::FragmentUniforms u{};
		FOG_COL_VERT.getRGBColor(u.fogColVert);
		FOG_COL_RAM.getRGBColor(u.fogColRam);
		u.fogDensity = FOG_DENSITY.get() * config::ExtraDepthScale;
		rendContext->fog_clamp_min.getRGBAColor(u.colorClampMin);
		rendContext->fog_clamp_max.getRGBAColor(u.colorClampMax);
		u.alphaTestValue = (PT_ALPHA_REF & 0xFF) / 255.0f;
		if (dithering)
		{
			switch (rendContext->fb_W_CTRL.fb_packmode)
			{
			case 0: // 0555 KRGB 16 bit
			case 3: // 1555 ARGB 16 bit
				u.ditherDivisor[0] = u.ditherDivisor[1] = u.ditherDivisor[2] = 2.f;
				break;
			case 1: // 565 RGB 16 bit
				u.ditherDivisor[0] = u.ditherDivisor[2] = 2.f;
				u.ditherDivisor[1] = 4.f;
				break;
			case 2: // 4444 ARGB 16 bit
				u.ditherDivisor[0] = u.ditherDivisor[1] = u.ditherDivisor[2] = 1.f;
				break;
			default:
				break;
			}
			u.ditherDivisor[3] = 1.f;
		}
		return u;
	}

	// ---- Naomi 2 (same parameters as the Vulkan renderer's packNaomi2Uniforms) ----
	void uploadN2LightModels(const rend_context& ctx)
	{
		if (settings.platform.isNaomi2())
			metal::uploadN2LightModels(ctx.lightModels.data(), ctx.lightModels.size() * sizeof(N2LightModel));
	}

	void setN2Polygon(const PolyParam& pp)
	{
		metal::N2PolyUniforms u{};
		memcpy(u.mvMat, rendContext->matrices[pp.mvMatrix].mat, sizeof(u.mvMat));
		memcpy(u.normalMat, rendContext->matrices[pp.normalMatrix].mat, sizeof(u.normalMat));
		memcpy(u.projMat, rendContext->matrices[pp.projMatrix].mat, sizeof(u.projMat));
		u.bumpMapping = pp.pcw.Texture == 1 && pp.tcw.PixelFmt == PixelBumpMap;
		for (int i = 0; i < 2; i++)
		{
			u.envMapping[i] = pp.envMapping[i];
			u.glossCoef[i] = pp.glossCoef[i];
			u.constantColor[i] = pp.constantColor[i];
		}
		metal::setN2Polygon(u, pp.lightModel);
	}

	// A Naomi 2 modifier volume only needs the model-view and projection matrices
	void setN2ModVol(const ModifierVolumeParam& param)
	{
		metal::N2PolyUniforms u{};
		memcpy(u.mvMat, rendContext->matrices[param.mvMatrix].mat, sizeof(u.mvMat));
		memcpy(u.projMat, rendContext->matrices[param.projMatrix].mat, sizeof(u.projMat));
		metal::setN2Polygon(u, 0);
	}

	void drawList(u32 listType, bool sortTriangles, const std::vector<PolyParam>& polys, u32 first, u32 last)
	{
		if (first == last)
			return;
		const PolyParam *end = polys.data() + last;
		for (const PolyParam *pp = &polys[first]; pp != end; pp++)
			if (pp->count > 2)
				drawPoly(listType, sortTriangles, *pp, pp->first, pp->count);
	}

	void setTileClipScissor(u32 tileclip)
	{
		Rect clipRect;
		if (matrices.getTileClip(tileclip, clipRect) == TileClipping::Outside)
			metal::setScissor(clipRect.origin.x, clipRect.origin.y, clipRect.size.x, clipRect.size.y);
		else
			metal::setScissor(baseScissor.origin.x, baseScissor.origin.y, baseScissor.size.x, baseScissor.size.y);
	}

	// Same algorithm as the Vulkan renderer (Drawer::DrawModVols): build the volumes in the stencil buffer,
	// then darken the shadowable pixels that ended up inside one.
	void drawModVols(u32 first, u32 count)
	{
		if (count == 0 || rendContext->modtrig.empty() || !config::ModifierVolumes)
			return;
		static_assert(sizeof(ModTriangle) == 36, "ModTriangle layout changed");

		const ModifierVolumeParam *params = &rendContext->global_param_mvo[first];
		int modBase = -1;
		for (u32 cmv = 0; cmv < count; cmv++)
		{
			const ModifierVolumeParam& param = params[cmv];
			if (param.count == 0)
				continue;
			const bool n2 = param.isNaomi2();
			if (n2 && !metal::naomi2Supported())
				continue;
			const u32 mvMode = param.isp.DepthMode;
			if (modBase == -1)
				modBase = param.first;

			setTileClipScissor(param.tileclip);
			if (n2)
				setN2ModVol(param);	// also used by the sum below, as in the Vulkan renderer
			if (!param.isp.VolumeLast && mvMode > 0)
				metal::drawModVol(metal::ModVolMode::Or, param.isp.CullMode, param.first, param.count, n2);	// open volume or quad
			else
				metal::drawModVol(metal::ModVolMode::Xor, param.isp.CullMode, param.first, param.count, n2);	// closed volume

			if (mvMode == 1 || mvMode == 2)
			{
				// Sum the area
				metal::drawModVol(mvMode == 1 ? metal::ModVolMode::Inclusion : metal::ModVolMode::Exclusion,
						param.isp.CullMode, modBase, param.first + param.count - modBase, n2);
				modBase = -1;
			}
		}
		setTileClipScissor(0);
		metal::drawModVolFinal(1.f - FPU_SHAD_SCALE.scale_factor / 256.f);
	}

	void drawSorted(u32 first, u32 last, bool multipass)
	{
		const std::vector<SortedTriangle>& polys = rendContext->sortedTriangles;
		for (u32 idx = first; idx < last; idx++)
			drawPoly(ListType_Translucent, true, rendContext->global_param_tr[polys[idx].polyIndex],
					polys[idx].first, polys[idx].count);
		if (multipass && config::TranslucentPolygonDepthMask)
		{
			// Write to the depth buffer now. The next render pass might need it. (Cosmic Smash)
			for (u32 idx = first; idx < last; idx++)
			{
				const SortedTriangle& param = polys[idx];
				const PolyParam& polyParam = rendContext->global_param_tr[param.polyIndex];
				if (polyParam.isp.ZWriteDis)
					continue;
				if (polyParam.isNaomi2())
				{
					if (!metal::naomi2Supported())
						continue;
					setN2Polygon(polyParam);
				}
				setTileClipScissor(polyParam.tileclip);
				metal::drawDepthPass(polyParam.isp.CullMode, param.first, param.count, polyParam.isNaomi2());
			}
		}
	}


	void drawPoly(u32 listType, bool sortTriangles, const PolyParam& poly, u32 first, u32 count, PolyVariant v = {})
	{
		if (poly.isNaomi2() && !metal::naomi2Supported())
			return;
		const TSP tsp0 = v.area1 ? poly.tsp1 : poly.tsp;
		const TCW tcw0 = v.area1 ? poly.tcw1 : poly.tcw;
		BaseTextureCacheData *texture = v.area1 ? poly.texture1 : poly.texture;

		// Tile clipping
		Rect clipRect;
		const TileClipping tileClip = matrices.getTileClip(poly.tileclip, clipRect);
		if (tileClip == TileClipping::Outside)
			metal::setScissor(clipRect.origin.x, clipRect.origin.y, clipRect.size.x, clipRect.size.y);
		else
			metal::setScissor(baseScissor.origin.x, baseScissor.origin.y, baseScissor.size.x, baseScissor.size.y);

		float trilinearAlpha = 1.f;
		if (tsp0.FilterMode > 1 && poly.pcw.Texture && listType != ListType_Punch_Through && tcw0.MipMapped == 1)
		{
			trilinearAlpha = 0.25f * (tsp0.MipMapD & 0x3);
			if (tsp0.FilterMode == 2)
				// Trilinear pass A
				trilinearAlpha = 1.f - trilinearAlpha;
		}
		int gpuPalette = texture == nullptr || !texture->gpuPalette ? 0 : tsp0.FilterMode + 1;
		float paletteIndex = 0.f;
		if (gpuPalette != 0)
		{
			if (config::TextureFiltering == 1)
				gpuPalette = 1; // force nearest
			else if (config::TextureFiltering == 2)
				gpuPalette = 2; // force linear
			if (tcw0.PixelFmt == PixelPal4)
				paletteIndex = float(tcw0.PalSelect << 4) / 1023.f;
			else
				paletteIndex = float((tcw0.PalSelect >> 4) << 8) / 1023.f;
		}

		metal::PolyConstants pc{};
		if (tileClip == TileClipping::Inside)
		{
			pc.clipTest[0] = (float)clipRect.origin.x;
			pc.clipTest[1] = (float)clipRect.origin.y;
			pc.clipTest[2] = (float)(clipRect.origin.x + clipRect.size.x);
			pc.clipTest[3] = (float)(clipRect.origin.y + clipRect.size.y);
		}
		pc.trilinearAlpha = trilinearAlpha;
		pc.paletteIndex = paletteIndex;
		metal::setPolyConstants(pc);

		metal::DrawState st;
		st.gouraud = poly.pcw.Gouraud == 1;
		st.alphaTest = listType == ListType_Punch_Through;
		st.insideClip = (poly.tileclip >> 28) == 3;
		st.useAlpha = tsp0.UseAlpha;
		st.texture = poly.pcw.Texture;
		st.ignoreTexAlpha = tsp0.IgnoreTexA || tcw0.PixelFmt == Pixel565;
		st.offset = poly.pcw.Offset;
		st.bumpmap = tcw0.PixelFmt == PixelBumpMap;
		st.clamping = tsp0.ColorClamp;
		st.trilinear = poly.pcw.Texture && tsp0.FilterMode > 1 && listType != ListType_Punch_Through && tcw0.MipMapped == 1;
		st.dithering = v.oitPass < 0 && dithering;	// per-pixel mode: dithering is done by the resolve pass
		st.shaderInstr = tsp0.ShadInstr;
		st.fog = config::Fog ? tsp0.FogCtrl : 2;
		st.palette = gpuPalette;
		st.srcBlend = tsp0.SrcInstr;
		st.dstBlend = tsp0.DstInstr;
		st.cullMode = poly.isp.CullMode;
		st.oitPass = v.oitPass;
		st.area1 = v.area1;
		st.shadowed = v.shadowed;
		st.naomi2 = poly.isNaomi2();
		if (v.oitPass < 0)
		{
			if (listType == ListType_Punch_Through || sortTriangles)
				st.depthFunc = 6; // greater or equal
			else
				st.depthFunc = poly.isp.DepthMode;
			if (sortTriangles)
				st.depthWrite = false;
			else if (listType == ListType_Punch_Through)
				// Z Write Disable seems to be ignored for punch-through.
				st.depthWrite = true;
			else
				st.depthWrite = !poly.isp.ZWriteDis;
			if (listType == ListType_Opaque || listType == ListType_Punch_Through)
				st.stencilMode = poly.pcw.Shadow != 0 ? 2 : 1;
			else
				st.stencilMode = 0;
			st.triangleList = sortTriangles && !config::PerStripSorting;
		}
		else
		{
			// Per-pixel mode (Vulkan OITPipelineManager::CreatePipeline)
			if (listType == ListType_Punch_Through || (listType == ListType_Translucent && sortTriangles))
				st.depthFunc = 6;
			else
				st.depthFunc = poly.isp.DepthMode;
			if (listType == ListType_Punch_Through)
				st.depthWrite = true;
			else
				st.depthWrite = !poly.isp.ZWriteDis;
			if (v.oitPass == 1 && listType != ListType_Translucent && v.afterPrepass)
			{
				// The colour pass draws again over the depth of the depth pass: equal depths must pass
				if (st.depthFunc == 4)		// greater
					st.depthFunc = 6;
				else if (st.depthFunc == 1)	// less
					st.depthFunc = 3;
				else if (st.depthFunc == 5 && st.depthWrite)	// not equal
					st.depthFunc = 7;
			}
			if (v.oitPass == 0 && listType != ListType_Translucent)
				st.stencilMode = poly.pcw.Shadow != 0 ? 2 : 1;
			else if (v.oitPass == 1)
				st.stencilMode = v.stencilTest;
			else
				st.stencilMode = 0;
			st.triangleList = false;
		}
		metal::setState(st);
		if (st.naomi2)
			setN2Polygon(poly);

		if (v.oitPass == 2)
		{
			// sequence number of the translucent fragments: polygon number << 17 + vertex index
			const u32 firstVertexIdx = rendContext->idx[rendContext->global_param_tr[0].first];
			metal::setPolyNumber((int)((&poly - &rendContext->global_param_tr[0]) << 17) - (int)firstVertexIdx);
		}

		if (poly.pcw.Texture)
		{
			TSP tsp = tsp0;
			if (texture != nullptr && texture->gpuPalette)
				tsp.FilterMode = 0;
			else if (config::TextureFiltering == 1)
				tsp.FilterMode = 0;
			else if (config::TextureFiltering == 2)
				tsp.FilterMode = 1;
			metal::SamplerDesc sd;
			sd.linear = tsp.FilterMode != 0;
			sd.mipLinear = listType != ListType_Punch_Through && sd.linear;
			sd.clampU = tsp.ClampU;
			sd.clampV = tsp.ClampV;
			sd.flipU = tsp.FlipU;
			sd.flipV = tsp.FlipV;
			if (sd.linear && listType != ListType_Punch_Through && config::AnisotropicFiltering > 1)
				sd.anisotropy = config::AnisotropicFiltering;
			const MetalTexture *tex = static_cast<const MetalTexture *>(texture);
			metal::bindTexture(tex != nullptr ? tex->getHandle() : nullptr, sd);
		}
		metal::drawIndexed(first, count);
	}

	// ---- per-pixel mode ----

	void drawOitList(u32 listType, bool sortTriangles, int pass, const std::vector<PolyParam>& polys, u32 first, u32 last,
			bool afterPrepass = false)
	{
		if (first == last)
			return;
		const PolyParam *end = polys.data() + last;
		for (const PolyParam *pp = &polys[first]; pp != end; pp++)
		{
			if (pp->count <= 2)
				continue;
			if (pass == 0 && listType == ListType_Translucent && pp->isp.ZWriteDis)
				continue;	// translucent depth-only pass: nothing to write
			PolyVariant v;
			v.afterPrepass = afterPrepass;
			v.oitPass = pass;
			if (pass == 1 && listType != ListType_Translucent && pp->pcw.Shadow != 0 && modVolsInPass)
			{
				// Pixels inside a modifier volume (stencil == 0x81): second volume parameters or darker
				const bool twoVolumes = pp->tsp1.full != (u32)-1 || pp->tcw1.full != (u32)-1;
				PolyVariant inside = v;
				inside.area1 = twoVolumes;
				inside.shadowed = !twoVolumes;
				inside.stencilTest = 3;
				drawPoly(listType, sortTriangles, *pp, pp->first, pp->count, inside);
				v.stencilTest = 4;
			}
			drawPoly(listType, sortTriangles, *pp, pp->first, pp->count, v);
		}
	}

	// Builds the opaque modifier volumes in the stencil buffer (no final pass in per-pixel mode),
	// or applies the translucent ones to the per-pixel lists
	template<bool Translucent>
	void drawOitModVols(const std::vector<ModifierVolumeParam>& volumes, u32 first, u32 count)
	{
		if (count == 0 || rendContext->modtrig.empty() || !config::ModifierVolumes)
			return;
		const ModifierVolumeParam *params = &volumes[first];
		int modBase = -1;
		for (u32 cmv = 0; cmv < count; cmv++)
		{
			const ModifierVolumeParam& param = params[cmv];
			if (param.count == 0)
				continue;
			const bool n2 = param.isNaomi2();
			if (n2 && !metal::naomi2Supported())
				continue;
			const u32 mvMode = param.isp.DepthMode;
			if (modBase == -1)
				modBase = param.first;
			const metal::ModVolMode mode = !param.isp.VolumeLast && mvMode > 0 ? metal::ModVolMode::Or : metal::ModVolMode::Xor;
			if (Translucent)
			{
				metal::setScissor(baseScissor.origin.x, baseScissor.origin.y, baseScissor.size.x, baseScissor.size.y);
				if (n2)
					setN2ModVol(param);
				metal::drawTrModVol(mode, param.isp.CullMode, param.first, param.count, n2);
			}
			else
			{
				setTileClipScissor(param.tileclip);
				if (n2)
					setN2ModVol(param);
				metal::drawModVol(mode, param.isp.CullMode, param.first, param.count, n2);
				modVolsInPass = true;
			}
			if (mvMode == 1 || mvMode == 2)
			{
				// Sum the area
				const metal::ModVolMode sum = mvMode == 1 ? metal::ModVolMode::Inclusion : metal::ModVolMode::Exclusion;
				if (Translucent)
				{
					metal::oitAppendBarrier();
					if (n2)
						setN2ModVol(param);	// the barrier starts a new encoder
					metal::drawTrModVol(sum, param.isp.CullMode, modBase, param.first + param.count - modBase, n2);
					metal::oitAppendBarrier();
				}
				else
					metal::drawModVol(sum, param.isp.CullMode, modBase, param.first + param.count - modBase, n2);
				modBase = -1;
			}
		}
	}

	// Same structure as the Vulkan OITDrawer::Draw
	bool drawOit(rend_context *ctx, metal::Handle fogTexture, metal::Handle paletteTexture, metal::Handle rttTarget)
	{
		const int width = ctx->framebufferWidth;
		const int height = ctx->framebufferHeight;
		metal::setTileMerge(config::PerPixelTileMerge);
		if (!metal::oitBeginFrame(rttTarget, width, height, ctx->clearFramebuffer, config::PerPixelTileMemory))
			return false;

		dithering = config::EmulateFramebuffer && ctx->fb_W_CTRL.fb_dither && ctx->fb_W_CTRL.fb_packmode <= 3;
		metal::FragmentUniforms frag = makeFragmentUniforms();
		frag.shadeScale = FPU_SHAD_SCALE.scale_factor / 256.f;

		matrices.CalcMatrices(ctx, width, height);
		baseScissor = matrices.getBaseScissor();
		setFirstProvokingVertex(*ctx);

		metal::VertexUniforms vtx;
		memcpy(vtx.ndcMat, glm::value_ptr(matrices.GetNormalMatrix()), sizeof(vtx.ndcMat));
		metal::uploadGeometry(ctx->verts.data(), ctx->verts.size() * sizeof(Vertex),
				ctx->idx.data(), ctx->idx.size() * sizeof(u32));
		if (config::ModifierVolumes && !ctx->modtrig.empty())
			metal::uploadModVolGeometry(ctx->modtrig.data(), ctx->modtrig.size() * sizeof(ModTriangle));
		uploadN2LightModels(*ctx);

		// Translucent polygon parameters for the resolve pass
		trPolyParams.resize(ctx->global_param_tr.size() * 2);
		for (size_t i = 0; i < ctx->global_param_tr.size(); i++)
		{
			const PolyParam& pp = ctx->global_param_tr[i];
			trPolyParams[i * 2] = (pp.tsp.full & 0xffff00c0) | ((pp.isp.full >> 16) & 0xe400) | ((pp.pcw.full >> 7) & 1);
			trPolyParams[i * 2 + 1] = pp.tsp1.full;
		}
		metal::oitUploadPolyParams(trPolyParams.data(), trPolyParams.size());
		metal::setFrameUniforms(vtx, frag, fogTexture, paletteTexture);

		RenderPass previous{};
		const size_t passCount = ctx->render_passes.size();
		for (size_t i = 0; i < passCount; i++)
		{
			const RenderPass& current = ctx->render_passes[i];
			const bool finalPass = i + 1 == passCount;
			if (i > 0)
				metal::oitBeginGeometryPass();
			modVolsInPass = false;

			// Depth and stencil. Only needed for the opaque modifier volumes, which must be built against the
			// finished depth before the colour is drawn: without any, the opaque and punch-through polygons are
			// drawn once, as by the normal renderer.
			const bool opaqueModVols = config::ModifierVolumes && !ctx->modtrig.empty() && current.mvo_count > previous.mvo_count;
			if (opaqueModVols)
			{
				drawOitList(ListType_Opaque, false, 0, ctx->global_param_op, previous.op_count, current.op_count);
				drawOitList(ListType_Punch_Through, false, 0, ctx->global_param_pt, previous.pt_count, current.pt_count);
				drawOitModVols<false>(ctx->global_param_mvo, previous.mvo_count, current.mvo_count - previous.mvo_count);
			}

			// Colour
			drawOitList(ListType_Opaque, false, 1, ctx->global_param_op, previous.op_count, current.op_count, opaqueModVols);
			drawOitList(ListType_Punch_Through, false, 1, ctx->global_param_pt, previous.pt_count, current.pt_count, opaqueModVols);

			// Translucent
			bool appended = false;
			if (current.autosort)
			{
				if (current.tr_count > previous.tr_count)
				{
					metal::oitBeginAppendPass();
					drawOitList(ListType_Translucent, true, 2, ctx->global_param_tr, previous.tr_count, current.tr_count);
					if (current.mv_op_tr_shared)
						drawOitModVols<true>(ctx->global_param_mvo, previous.mvo_count, current.mvo_count - previous.mvo_count);
					else
						drawOitModVols<true>(ctx->global_param_mvo_tr, previous.mvo_tr_count, current.mvo_tr_count - previous.mvo_tr_count);
					appended = true;
				}
			}
			else
				drawOitList(ListType_Translucent, false, 1, ctx->global_param_tr, previous.tr_count, current.tr_count);

			if (appended || (dithering && finalPass))
				metal::oitResolve(dithering && finalPass);

			if (!finalPass && current.tr_count > previous.tr_count)
			{
				// Translucent depth-only pass: the next render pass might need it
				metal::oitBeginGeometryPass();
				drawOitList(ListType_Translucent, current.autosort, 0, ctx->global_param_tr, previous.tr_count, current.tr_count);
			}
			previous = current;
		}
		metal::endGameFrame();
		rendContext = nullptr;
		return true;
	}

	std::vector<u32> trPolyParams;
	bool modVolsInPass = false;
	rend_context *rendContext = nullptr;
	TransformMatrix matrices;
	Rect baseScissor;
	bool dithering = false;
};

// ---------------------------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------------------------

class MetalRenderer final : public Renderer
{
public:
	bool Init() override
	{
		NOTICE_LOG(RENDERER, "MetalRenderer::Init");
		if (!metal::init(config::PerPixelLayers, config::PixelBufferSize))
			return false;
		instance = this;
		metal::setLastFrameCallback([]() {
			if (instance != nullptr && !instance->clearLastFrame)
				instance->drawFrameQuad();
		});
		return true;
	}

	void Term() override
	{
		finishPendingWrites();
		textureCache.Clear();
		for (metal::Handle& h : fogRing) {
			metal::releaseHandle(h);
			h = nullptr;
		}
		fogTexture = nullptr;
		for (metal::Handle& h : paletteRing) {
			metal::releaseHandle(h);
			h = nullptr;
		}
		paletteTexture = nullptr;
		metal::releaseHandle(rttBuffer);
		rttBuffer = nullptr;
		metal::releaseHandle(framebufferTexture);
		framebufferTexture = nullptr;
		metal::setLastFrameCallback(nullptr);
		instance = nullptr;
		metal::term();
		rendContext = nullptr;
	}

	BaseTextureCacheData *GetTexture(TSP tsp, TCW tcw, int area = 0) override
	{
		MetalTexture *tf = textureCache.getTextureCacheData(tsp, tcw, area);
		//update if needed
		if (tf->NeedsUpdate())
		{
			if (!tf->Update())
				return nullptr;
		}
		else if (tf->IsCustomTextureAvailable())
			tf->CheckCustomTexture();
		return tf;
	}

	void Process(TA_context *ctx) override
	{
		const auto processStart = std::chrono::steady_clock::now();
		// the textures of this frame may be the results of the previous render to texture
		finishPendingWrites();
		rendContext = &ctx->rend;
		if (!ctx->rend.isRTT)
		{
			framebufferRendered = false;
			if (!config::EmulateFramebuffer)
				clearLastFrame = false;
		}
		if (resetTextureCache) {
			textureCache.Clear();
			resetTextureCache = false;
		}
		textureCache.Cleanup();
		if (!ctx->rend.isRTT && ctx->rend.swapInterval > 0 && GraphicsContext::Instance() != nullptr)
			GraphicsContext::Instance()->setSwapInterval(ctx->rend.swapInterval);
		ta_parse(ctx, true);

		checkFogTexture();
		checkPaletteTexture();
		metal::noteProcessTime(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - processStart).count());
	}

	bool Render() override
	{
		if (rendContext->isRTT)
		{
			renderToTexture();
			return false;
		}
		if (!drawer.draw(rendContext, fogTexture, paletteTexture))
			return false;
		if (config::EmulateFramebuffer)
		{
			// The frame goes to emulated VRAM; it's displayed later through RenderFramebuffer
			writeFramebuffer();
			return true;
		}
		frameRendered = true;
		frameWidth = rendContext->framebufferWidth;
		frameHeight = rendContext->framebufferHeight;
		aspectRatio = getOutputFramebufferAspectRatio();
		framebufferRendered = false;
		if (!renderLogged) {
			NOTICE_LOG(RENDERER, "MetalRenderer: first game frame rendered (%d x %d)", frameWidth, frameHeight);
			renderLogged = true;
		}
		return true;
	}

	void RenderFramebuffer(const FramebufferInfo& info) override
	{
		// with framebuffer emulation, the frame to display is the last one written to VRAM
		finishPendingWrites();
		rendContext = nullptr;
		metal::releaseHandle(framebufferTexture);
		framebufferTexture = nullptr;

		if (info.fb_r_ctrl.fb_enable == 0 || info.vo_control.blank_video == 1)
		{
			// Video output disabled
			u8 rgba[]{ (u8)info.vo_border_col._red, (u8)info.vo_border_col._green, (u8)info.vo_border_col._blue, 255 };
			framebufferTexture = metal::createTexture(1, 1, 1, metal::TexFormat::RGBA8);
			metal::uploadTextureLevel(framebufferTexture, 0, 1, 1, rgba, 4);
			fbWidth = fbHeight = 1;
		}
		else
		{
			PixelBuffer<u32> pb;
			int width;
			int height;
			ReadFramebuffer(info, pb, width, height);
			framebufferTexture = metal::createTexture(width, height, 1, metal::TexFormat::RGBA8);
			metal::uploadTextureLevel(framebufferTexture, 0, width, height, pb.data(), (size_t)width * 4);
			fbWidth = width;
			fbHeight = height;
		}
		framebufferRendered = true;
		frameRendered = true;
		clearLastFrame = false;
	}

	bool RenderLastFrame() override {
		return !clearLastFrame;
	}

	bool Present() override
	{
		if (clearLastFrame)
			return false;
		// Like the Vulkan renderer: only present when a new frame was rendered since the last present.
		// Presenting duplicates makes the main loop spend a display refresh per extra Present message,
		// which halves the emulation speed.
		if (!frameRendered)
			return false;
		frameRendered = false;
		const auto presentStart = std::chrono::steady_clock::now();
		const bool ok = doPresent();
		metal::notePresentTime(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - presentStart).count());
		return ok;
	}

private:
	// The last frame (game or 2D framebuffer) and where it goes on the drawable
	struct FrameQuad
	{
		metal::Handle texture = nullptr;	// null: the game render target
		bool gameTarget = false;
		float quad[20];
		int x = 0, y = 0, width = 0, height = 0;
	};

	bool getFrameQuad(FrameQuad& fq)
	{
		bool haveContent = false;
		float ar = 4.f / 3.f;
		int texWidth = 640;
		int texHeight = 480;
		if (framebufferRendered || config::EmulateFramebuffer)
		{
			fq.texture = framebufferTexture;
			haveContent = fq.texture != nullptr;
			ar = getDCFramebufferAspectRatio();
			texWidth = fbWidth;
			texHeight = fbHeight;
		}
		else if (metal::hasGameTarget())
		{
			haveContent = true;
			fq.gameTarget = true;
			ar = aspectRatio;
			texWidth = frameWidth;
			texHeight = frameHeight;
		}
		if (!haveContent)
			return false;
		const int width = settings.display.width;
		const int height = settings.display.height;
		static const float quad[20] = {
			-1, -1, 0, 0, 0,
			 1, -1, 0, 1, 0,
			-1,  1, 0, 0, 1,
			 1,  1, 0, 1, 1,
		};
		memcpy(fq.quad, quad, sizeof(quad));
		float shiftX, shiftY;
		getVideoShift(shiftX, shiftY);
		fq.quad[0] = fq.quad[10] = -1.f + shiftX * 2.f / texWidth;
		fq.quad[5] = fq.quad[15] = fq.quad[0] + 2;
		fq.quad[1] = fq.quad[6] = -1.f + shiftY * 2.f / texHeight;
		fq.quad[11] = fq.quad[16] = fq.quad[1] + 2;

		int dx = 0;
		int dy = 0;
		getWindowboxDimensions(width, height, ar, dx, dy, config::Rotate90);
		fq.x = dx;
		fq.y = dy;
		fq.width = width - dx * 2;
		fq.height = height - dy * 2;
		return fq.width > 0 && fq.height > 0;
	}

	// Draws the last frame into the drawable's current pass (menu background)
	bool drawFrameQuad()
	{
		FrameQuad fq;
		if (!getFrameQuad(fq))
			return false;
		metal::presentTexture(fq.texture, fq.x, fq.y, fq.width, fq.height, fq.quad,
				config::Rotate90, !config::LinearInterpolation, false);
		return true;
	}

	bool doPresent()
	{
		FrameQuad fq;
		const bool haveContent = getFrameQuad(fq);
		// MetalFX: upscale the game image to the size it's shown at (in texture orientation)
		if (haveContent && fq.gameTarget && config::MetalFXUpscaling)
			metal::requestUpscale(config::Rotate90 ? fq.height : fq.width, config::Rotate90 ? fq.width : fq.height);
		else
			metal::requestUpscale(0, 0);
		if (!metal::beginScreenPass())
			return false;
		if (haveContent)
			metal::presentTexture(fq.texture, fq.x, fq.y, fq.width, fq.height, fq.quad,
					config::Rotate90, !config::LinearInterpolation, false);
		if (!presentLogged) {
			NOTICE_LOG(RENDERER, "MetalRenderer: first frame presented (content %d)", (int)haveContent);
			presentLogged = true;
		}
		gui_draw_osd();
		imguiDriver->renderDrawData(ImGui::GetDrawData(), false);
		return true;
	}

	// Full framebuffer emulation: read the native-resolution frame back, scale it like the PVR scaler
	// and write it to VRAM in the frame buffer pixel format (Vulkan: BaseDrawer::scaleAndWriteFramebuffer)
	void writeFramebuffer()
	{
		const int width = rendContext->globClip.x;
		const int height = rendContext->globClip.y;
		if (width <= 0 || height <= 0)
			return;
		glm::ivec2 scaledSize;
		Rect finalClip;
		getWriteFBToVramParams(*rendContext, scaledSize, finalClip);

		// The GPU copies the frame in the background; it's written to VRAM before anything reads it
		PendingWrite pw{};
		pw.readback = metal::beginReadback(nullptr, width, height);
		if (pw.readback == nullptr)
			return;
		pw.framebuffer = true;
		pw.width = width;
		pw.height = height;
		pw.scaledWidth = scaledSize.x;
		pw.scaledHeight = scaledSize.y;
		pw.address = rendContext->fb_W_SOF1 & VRAM_MASK;
		pw.ctrl = rendContext->fb_W_CTRL;
		pw.lineStride = rendContext->fb_W_LINESTRIDE * 8;
		pw.clip = finalClip;
		pendingWrites.push_back(pw);
		if (!fbWriteLogged) {
			NOTICE_LOG(RENDERER, "Metal: framebuffer emulation, writing %d x %d (scaled %d x %d) to VRAM @ %06x",
					width, height, scaledSize.x, scaledSize.y, pw.address);
			fbWriteLogged = true;
		}
	}

	// GPU results waiting to be written to emulated VRAM (render to texture copies, emulated framebuffer)
	struct PendingWrite
	{
		metal::Readback readback;
		bool framebuffer;
		int width;
		int height;
		int scaledWidth;
		int scaledHeight;
		u32 address;
		FB_W_CTRL_type ctrl;
		u32 lineStride;
		Rect clip;
	};
	std::vector<PendingWrite> pendingWrites;

	// Writes the finished readbacks to VRAM. Called before anything reads VRAM: the texture cache
	// (Process), the frame buffer display (RenderFramebuffer). The GPU is normally long done by then.
	void finishPendingWrites()
	{
		for (PendingWrite& pw : pendingWrites)
		{
			PixelBuffer<u32> pixels;
			pixels.init(pw.width, pw.height);
			if (!metal::finishReadback(pw.readback, pixels.data()))
				continue;
			if (!pw.framebuffer)
			{
				WriteTextureToVRam(pw.width, pw.height, (u8 *)pixels.data(), (u16 *)&vram[pw.address], pw.ctrl, pw.lineStride, pw.clip);
			}
			else if (pw.scaledWidth > 0 && pw.scaledHeight > 0 && (pw.scaledWidth != pw.width || pw.scaledHeight != pw.height))
			{
				PixelBuffer<u32> scaled;
				scaled.init(pw.scaledWidth, pw.scaledHeight);
				scaleBilinear(pixels.data(), pw.width, pw.height, scaled.data(), pw.scaledWidth, pw.scaledHeight);
				WriteFramebuffer(pw.scaledWidth, pw.scaledHeight, (u8 *)scaled.data(), pw.address, pw.ctrl, pw.lineStride, pw.clip);
			}
			else
			{
				WriteFramebuffer(pw.width, pw.height, (u8 *)pixels.data(), pw.address, pw.ctrl, pw.lineStride, pw.clip);
			}
		}
		pendingWrites.clear();
	}

	static void scaleBilinear(const u32 *src, int sw, int sh, u32 *dst, int dw, int dh)
	{
		const float sx = (float)sw / dw;
		const float sy = (float)sh / dh;
		for (int y = 0; y < dh; y++)
		{
			const float fy = std::max(0.f, (y + 0.5f) * sy - 0.5f);
			const int y0 = std::min((int)fy, sh - 1);
			const int y1 = std::min(y0 + 1, sh - 1);
			const float wy = fy - y0;
			for (int x = 0; x < dw; x++)
			{
				const float fx = std::max(0.f, (x + 0.5f) * sx - 0.5f);
				const int x0 = std::min((int)fx, sw - 1);
				const int x1 = std::min(x0 + 1, sw - 1);
				const float wx = fx - x0;
				const u8 *p00 = (const u8 *)&src[y0 * sw + x0];
				const u8 *p01 = (const u8 *)&src[y0 * sw + x1];
				const u8 *p10 = (const u8 *)&src[y1 * sw + x0];
				const u8 *p11 = (const u8 *)&src[y1 * sw + x1];
				u8 *out = (u8 *)&dst[y * dw + x];
				for (int c = 0; c < 4; c++)
				{
					const float top = p00[c] + (p01[c] - p00[c]) * wx;
					const float bottom = p10[c] + (p11[c] - p10[c]) * wx;
					out[c] = (u8)(top + (bottom - top) * wy + 0.5f);
				}
			}
		}
	}

	// Same flow as the Vulkan renderer's TextureDrawer
	void renderToTexture()
	{
		const u32 textureAddr = rendContext->fb_W_SOF1 & VRAM_MASK;
		const int width = rendContext->framebufferWidth;
		const int height = rendContext->framebufferHeight;
		if (width <= 0 || height <= 0)
			return;
		if (!rttLogged) {
			NOTICE_LOG(RENDERER, "Metal: first render to texture (%d x %d @ %06x, %s)", width, height, textureAddr,
					config::RenderToTextureBuffer ? "copy to VRAM" : "GPU texture");
			rttLogged = true;
		}
		if (!config::RenderToTextureBuffer)
		{
			int wpo2, hpo2;
			getPvrFramebufferSize(*rendContext, wpo2, hpo2);
			MetalTexture *texture = textureCache.getRTTexture(textureAddr, rendContext->fb_W_CTRL.fb_packmode, wpo2, hpo2);
			metal::Handle target = texture->getRenderTarget(width, height);
			if (target == nullptr)
				return;
			drawer.draw(rendContext, fogTexture, paletteTexture, target);
			texture->dirty = 0;
			texture->unprotectVRam();
		}
		else
		{
			// Render, read back and write the result to VRAM in the requested pixel format
			if (rttBuffer == nullptr || rttBufferWidth != width || rttBufferHeight != height)
			{
				metal::releaseHandle(rttBuffer);
				rttBuffer = metal::createRenderTexture(width, height);
				rttBufferWidth = width;
				rttBufferHeight = height;
				if (rttBuffer == nullptr)
					return;
			}
			if (!drawer.draw(rendContext, fogTexture, paletteTexture, rttBuffer))
				return;
			// The GPU copies the result in the background; it's written to VRAM before the next frame reads it
			PendingWrite pw{};
			pw.readback = metal::beginReadback(rttBuffer, width, height);
			if (pw.readback == nullptr)
				return;
			pw.framebuffer = false;
			pw.width = width;
			pw.height = height;
			pw.address = textureAddr;
			pw.ctrl = rendContext->fb_W_CTRL;
			pw.lineStride = rendContext->fb_W_LINESTRIDE * 8;
			pw.clip = rendContext->fbClip;
			pendingWrites.push_back(pw);
		}
	}

	void checkFogTexture()
	{
		if (fogTexture == nullptr)
			updateFogTable = true;
		if (!updateFogTable || !config::Fog)
			return;
		updateFogTable = false;
		u8 texData[256];
		MakeFogTexture(texData);
		// rotate between textures created once (see checkPaletteTexture)
		fogSlot = (fogSlot + 1) % kRingSlots;
		if (fogRing[fogSlot] == nullptr)
			fogRing[fogSlot] = metal::createTexture(128, 2, 1, metal::TexFormat::R8);
		fogTexture = fogRing[fogSlot];
		metal::uploadTextureLevel(fogTexture, 0, 128, 2, texData, 128);
	}

	// The palette changes every frame in many games. Rotate between a few textures created once,
	// so the CPU never overwrites a palette that a frame still being drawn by the GPU is reading.
	void checkPaletteTexture()
	{
		if (paletteTexture != nullptr && !updatePalette)
			return;
		updatePalette = false;
		paletteSlot = (paletteSlot + 1) % kRingSlots;
		if (paletteRing[paletteSlot] == nullptr)
			paletteRing[paletteSlot] = metal::createTexture(1024, 1, 1, metal::TexFormat::RGBA8);
		paletteTexture = paletteRing[paletteSlot];
		metal::uploadTextureLevel(paletteTexture, 0, 1024, 1, palette32_ram, 1024 * 4);
	}

	rend_context *rendContext = nullptr;
	MetalTextureCache textureCache;
	MetalDrawer drawer;
	metal::Handle fogTexture = nullptr;
	metal::Handle paletteTexture = nullptr;
	metal::Handle framebufferTexture = nullptr;
	bool framebufferRendered = false;
	bool frameRendered = false;
	int frameWidth = 640;
	int frameHeight = 480;
	int fbWidth = 640;
	int fbHeight = 480;
	float aspectRatio = 4.f / 3.f;
	bool renderLogged = false;
	bool presentLogged = false;
	bool rttLogged = false;
	bool fbWriteLogged = false;
	static inline MetalRenderer *instance = nullptr;
	static constexpr int kRingSlots = 4;
	metal::Handle paletteRing[kRingSlots] = {};
	int paletteSlot = 0;
	metal::Handle fogRing[kRingSlots] = {};
	int fogSlot = 0;
	metal::Handle rttBuffer = nullptr;
	int rttBufferWidth = 0;
	int rttBufferHeight = 0;
};

Renderer *rend_Metal() {
	return new MetalRenderer();
}
