// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdlib>
#include <cstring>
#include "state.hpp"

using hbDNNHandle_t = void *;
using hbPackedDNNHandle_t = void *;
using hbDNNPackedHandle_t = void *;
using hbDNNTaskHandle_t = void *;
using hbUCPTaskHandle_t = void *;
constexpr int HB_DNN_TENSOR_TYPE_F32 = 1, HB_DNN_IMG_TYPE_RGB = 2, NONE = 0;
constexpr int HB_SYS_MEM_CACHE_CLEAN = 1, HB_SYS_MEM_CACHE_INVALIDATE = 2;

struct Shape {
    int numDimensions;
    int dimensionSize[4];
};
struct hbDNNTensorProperties {
    Shape validShape, alignedShape;
    int tensorType, quantiType, alignedByteSize;
    int stride[4];
};
struct Memory {
    void *virAddr;
};
struct hbDNNTensor {
    hbDNNTensorProperties properties;
#ifdef OSNET_UCP
    Memory sysMem;
#else
    Memory sysMem[4];
#endif
};

inline int hbDNNInitializeFromFiles(void **packed, const char **path, int) {
    fake::failure = *path;
    *packed = &fake::models;
    ++fake::models;
    return 0;
}
inline int hbDNNGetModelNameList(const char ***names, int *count, void *) {
    static const char *list[] = {"osnet"};
    *names = list;
    *count = 1;
    return 0;
}
inline int hbDNNGetModelHandle(void **model, void *packed, const char *) {
    *model = packed;
    return 0;
}
inline int hbDNNGetInputCount(int *count, void *) {
    *count = 1;
    return 0;
}
inline int hbDNNGetOutputCount(int *count, void *) {
    *count = 1;
    return 0;
}
inline int hbDNNRelease(void *) {
    --fake::models;
    return 0;
}

inline int hbDNNGetInputTensorProperties(hbDNNTensorProperties *props, void *, int) {
#ifdef OSNET_UCP
    // Include padding after every input row.
    *props = {{4, {1, 3, 256, 128}},   {}, HB_DNN_TENSOR_TYPE_F32, NONE, 405504,
              {405504, 135168, 528, 4}};
#else
    *props = {{4, {1, 256, 128, 3}}, {}, HB_DNN_IMG_TYPE_RGB, NONE, 98304, {}};
    props->alignedShape = props->validShape;
#endif
    if (fake::failure == "bad_shape") {
        props->validShape.dimensionSize[2] = 42;
    }
    return 0;
}

inline int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *props, void *, int) {
#ifdef OSNET_UCP
    *props = {{4, {1, 512, 1, 1}}, {}, HB_DNN_TENSOR_TYPE_F32, NONE, 4096, {4096, 8, 4, 4}};
#else
    *props = {{4, {1, 1, 1, 512}}, {}, HB_DNN_TENSOR_TYPE_F32, NONE, 2048, {2048, 2048, 2048, 4}};
    props->alignedShape = props->validShape;
#endif
    if (fake::failure == "bad_capacity") {
        props->alignedByteSize = 4;
    }
    return 0;
}

inline int allocate(Memory *memory, int size) {
    if (fake::failure == "allocation" && fake::allocations == 1) {
        return -1;
    }
    memory->virAddr = std::malloc(size);
    ++fake::allocations;
    return 0;
}
inline int release(Memory *memory) {
    std::free(memory->virAddr);
    --fake::allocations;
    return 0;
}

inline int submit(void **task, Memory input, Memory output, int step) {
    // Return deterministic unnormalized values at the declared device stride.
    *task = &fake::tasks;
    ++fake::tasks;
#ifdef OSNET_UCP
    std::memcpy(&fake::first_input, input.virAddr, sizeof(float));
#else
    fake::first_input = *static_cast<signed char *>(input.virAddr);
#endif
    for (int index = 0; index < 512; ++index) {
        const float value = index;
        std::memcpy(static_cast<char *>(output.virAddr) + index * step, &value, sizeof(value));
    }
    return fake::failure == "submission" ? -1 : 0;
}

inline int release_task(void *) {
    --fake::tasks;
    return fake::failure == "release" ? -1 : 0;
}
