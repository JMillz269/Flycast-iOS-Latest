/*
	Native Metal graphics context for Flycast (iOS / macOS).

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
#pragma once
#ifndef __OBJC__
#error "metal_context.h must only be included from Objective-C++ (.mm) files"
#endif
#include "wsi/context.h"

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

// Owns the MTLDevice, the command queue and the per-frame drawable / command buffer / encoder.
// Frame lifecycle (one presented frame):
//   beginFrame()      acquire drawable + command buffer
//   beginRenderPass() open the encoder on the drawable (clears it)
//   ... draw ...
//   endRenderPass()
//   present()         present the drawable and commit the command buffer
class MetalContext final : public GraphicsContext
{
public:
	// window is the CAMetalLayer to render to
	static void Create(void *window);
	static MetalContext *Instance();

	~MetalContext() override;

	std::string getDriverName() override { return "Metal"; }
	std::string getDriverVersion() override;
	bool isAMD() override { return false; }
	bool hasPerPixel() override { return true; }
	void resize() override;

	id<MTLDevice> getDevice() const { return device; }
	id<MTLCommandQueue> getQueue() const { return queue; }
	MTLPixelFormat getColorFormat() const { return layer.pixelFormat; }

	// Returns false if no drawable is available (the frame must then be skipped)
	bool beginFrame();
	bool isFrameActive() const { return drawable != nil; }
	id<CAMetalDrawable> getDrawable() const { return drawable; }
	// minimum on-screen duration of the next drawable (frame pacing of 30 fps games), 0 for none
	double pacingDuration();
	// Residency set of the layer's drawables, for the Metal 4 queue (nil if unavailable)
	id<MTLResidencySet> getLayerResidencySet() const API_AVAILABLE(ios(26.0), macos(26.0), tvos(26.0)) { return layer.residencySet; }
	id<MTLCommandBuffer> getCommandBuffer() const { return commandBuffer; }
	MTLRenderPassDescriptor *getRenderPassDescriptor() const { return passDescriptor; }

	id<MTLRenderCommandEncoder> beginRenderPass(MTLClearColor clearColor = MTLClearColorMake(0, 0, 0, 1));
	id<MTLRenderCommandEncoder> getEncoder() const { return encoder; }
	void endRenderPass();
	void present();

	int getWidth() const { return width; }
	// Frame pacing statistics since the last call: time blocked in nextDrawable, drawables presented,
	// longest wait, and wall time between the first and last present
	void takeStats(double& drawableWaitMs, double& maxWaitMs, int& presents, double& wallMs);
	int getHeight() const { return height; }

	// Metal 4 game queue <-> classic present queue synchronisation.
	// The next screen pass waits until the game queue has signalled gameEvent with value.
	void setGameFrameSync(id<MTLSharedEvent> event, uint64_t value) { gameEvent = event; gameValue = value; }
	// Signalled by the classic queue after each present; the game queue waits on it before reusing a frame slot
	id<MTLSharedEvent> getPresentEvent();
	uint64_t getPresentValue() const { return presentValue; }

private:
	double pacingLast = 0;	// frame pacing (seconds)
	double pacingAvg = 0;
	double pacingWait = 0;	// drawable wait since the last present
	bool pacing30 = false;
	bool pacingLogged30 = false;
	explicit MetalContext(void *window);
	void updateSize();

	CAMetalLayer *layer = nil;
	id<MTLDevice> device = nil;
	id<MTLCommandQueue> queue = nil;
	id<CAMetalDrawable> drawable = nil;
	id<MTLCommandBuffer> commandBuffer = nil;
	id<MTLRenderCommandEncoder> encoder = nil;
	MTLRenderPassDescriptor *passDescriptor = nil;
	int width = 0;
	int height = 0;
	double statWaitMs = 0;
	double statMaxWaitMs = 0;
	int statPresents = 0;
	double statFirstPresent = 0;
	double statLastPresent = 0;
	id<MTLSharedEvent> gameEvent = nil;
	uint64_t gameValue = 0;
	uint64_t waitedGameValue = 0;
	id<MTLSharedEvent> presentEvent = nil;
	uint64_t presentValue = 0;
};
