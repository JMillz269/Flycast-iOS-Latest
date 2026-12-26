#include "jit.h"

#if FEAT_SHREC == DYNAREC_JIT
#include "types.h"
#include "cfg/option.h"
#ifdef TARGET_IPHONE
#include "ios_jit_manager.h"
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
