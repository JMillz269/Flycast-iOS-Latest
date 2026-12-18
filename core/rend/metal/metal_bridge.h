/*
	Plain C++ interface to the Objective-C++ Metal code.

	Objective-C++ files get UIKit through the iOS prefix header, whose MacTypes.h defines a global
	'struct Rect' that conflicts with Flycast's (hw/pvr/ta_ctx.h). Everything that needs ta_ctx.h or
	Renderer_if.h therefore lives in .cpp files and talks to the Metal code through this header.
	GPL-2.0-or-later, see metal_context.h
*/
#pragma once

namespace metal
{
// Compile the MSL library and check function specialization. Returns false (and logs) on error.
bool initShaders();
void termShaders();
// Begin the render pass of the frame being presented (clears it). Returns false if no drawable is available.
bool beginGameFrame(double r, double g, double b, double a);
}
