// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

// Only the memory operations exercised by the host fixture are declared.
struct hbUCPSysMem {
  void *virAddr;
  int memSize;
};
constexpr int HB_SYS_MEM_CACHE_CLEAN = 1;
constexpr int HB_SYS_MEM_CACHE_INVALIDATE = 2;

int hbUCPMallocCached(hbUCPSysMem *, int, int);
int hbUCPFree(hbUCPSysMem *);
int hbUCPMemFlush(hbUCPSysMem *, int);
