#include "jit.h"

#if FEAT_SHREC == DYNAREC_JIT
#include "types.h"
#include "cfg/option.h"
#ifdef TARGET_IPHONE
#include "ios_jit_manager.h"
#include "virtmem.h"
#endif
#include <atomic>

namespace jit
{

#ifdef TARGET_IPHONE
static std::atomic<bool> allowed;
#else
static std::atomic<bool> allowed { true };
#endif

void update()
{
#ifdef TARGET_IPHONE
	// Trying to allocate executable memory isn't a reliable test: without JIT, iOS can return
	// a memory block that isn't executable instead of an error.
	if (!allowed && ios_process_is_debugged())
	{
		NOTICE_LOG(DYNAREC, "JIT is available");
		allowed = true;
	}
	// On TXM devices the JIT enabler's script stays attached until the JIT memory is set up. Until then, it stops
	// the whole app each time a write-protected page is accessed (textures, code), which is very slow.
	// So this must be done even if the recompilers aren't used.
	if (ios_debugger_attached())
	{
		NOTICE_LOG(DYNAREC, "Debugger attached");
		virtmem::txm_release_debugger();
		NOTICE_LOG(DYNAREC, "Debugger %s", ios_debugger_attached() ? "still attached: expect slowdowns" : "detached");
	}
#endif
}

bool available() {
	return allowed;
}

bool enabled()
{
	// The sound cpu and DSP recompilers are also used with the regular interpreter
	return available() && !(config::DynarecEnabled && config::CachedInterpreter);
}

} // namespace jit
#endif
