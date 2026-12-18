/*
	MSL library management for the native Metal renderer.
	GPL-2.0-or-later, see metal_context.h
*/
#include "metal_bridge.h"
#include "metal_context.h"
#include "metal_shaders.h"
#include "log/Log.h"

static id<MTLLibrary> quadLibrary = nil;

namespace metal
{

bool initShaders()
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
		quadLibrary = nil;
		return false;
	}
	NOTICE_LOG(RENDERER, "Metal: MSL library compiled, function specialization OK");
	return true;
}

void termShaders() {
	quadLibrary = nil;
}

bool beginGameFrame(double r, double g, double b, double a)
{
	MetalContext *ctx = MetalContext::Instance();
	return ctx != nullptr && ctx->beginRenderPass(MTLClearColorMake(r, g, b, a)) != nil;
}

}
