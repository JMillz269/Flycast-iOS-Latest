#pragma once
#include "build.h"

//
// Runtime availability of the recompilers.
// Generating machine code isn't always possible: iOS only allows it when a debugger (or JIT enabler) is or has been
// attached to the process, and never for App Store apps. The cached interpreter is used in this case.
//
namespace jit
{

#if FEAT_SHREC == DYNAREC_JIT

// Check if this process can generate and execute code. Called each time the emulation starts or resumes since
// JIT might have been enabled in the meantime.
void update();

// Result of the last check
bool available();

// True if the recompilers should be used: they're available and the user didn't select the cached interpreter
bool enabled();

#else

static inline void update() {}
static inline bool available() { return false; }
static inline bool enabled() { return false; }

#endif

} // namespace jit
