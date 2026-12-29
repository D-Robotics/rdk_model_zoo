// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>

// Each model belongs to one worker. Keep failure injection local to that thread.
namespace fake {
inline thread_local std::string failure;
inline thread_local int models = 0;
inline thread_local int allocations = 0;
inline thread_local int tasks = 0;
inline thread_local float first_input = 0;
} // namespace fake
