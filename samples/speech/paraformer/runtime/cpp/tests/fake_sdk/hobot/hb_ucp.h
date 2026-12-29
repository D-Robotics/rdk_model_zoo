// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

using hbUCPTaskHandle_t = void *;
struct hbUCPSchedParam {
  int backend;
};
constexpr int HB_UCP_BPU_CORE_ANY = -1;
#define HB_UCP_INITIALIZE_SCHED_PARAM(param) (*(param) = hbUCPSchedParam{})

int hbUCPSubmitTask(hbUCPTaskHandle_t, hbUCPSchedParam *);
int hbUCPWaitTaskDone(hbUCPTaskHandle_t, int);
int hbUCPReleaseTask(hbUCPTaskHandle_t);
