// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"

inline int hbDNNInferV2(void **task, hbDNNTensor *out, hbDNNTensor *in, void *) {
    return submit(task, in->sysMem, out->sysMem, 8);
}
