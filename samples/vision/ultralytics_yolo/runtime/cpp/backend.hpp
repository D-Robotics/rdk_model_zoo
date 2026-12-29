// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Native ASR adds the runtime root to its private SDK include path.
// Keep its existing include working without exposing SDK types through inc/.
#include "src/backend.hpp"
