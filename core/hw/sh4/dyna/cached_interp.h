#pragma once
#include "ngen.h"

// Sh4Dynarec that runs blocks without generating host code, for platforms that don't allow it
Sh4Dynarec *getSh4CachedInterpreter();
