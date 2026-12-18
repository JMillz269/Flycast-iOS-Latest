/*
	ImGui driver on top of the native Metal context.
	GPL-2.0-or-later, see metal_context.h
*/
#pragma once
#include "ui/imgui_driver.h"
#include <string>
#include <unordered_map>

class MetalDriver final : public ImGuiDriver
{
public:
	MetalDriver();
	~MetalDriver() override;

	void reset() override;
	void newFrame() override;
	void renderDrawData(ImDrawData *drawData, bool gui_open) override;
	void present() override;

	ImTextureID getTexture(const std::string& name) override;
	ImTextureID updateTexture(const std::string& name, const u8 *data, int width, int height, bool nearestSampling) override;
	void deleteTexture(const std::string& name) override;

private:
	void releaseTextures();

	// name -> retained id<MTLTexture> (stored as a CF pointer in the ImTextureID)
	std::unordered_map<std::string, ImTextureID> textures;
	bool frameReady = false;
};
