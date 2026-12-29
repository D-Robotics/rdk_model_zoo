// SPDX-License-Identifier: Apache-2.0
#include "matching.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifdef OSNET_UCP
#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#else
#include <dnn/hb_dnn.h>
#endif

namespace osnet {
namespace {
void require(bool ok, const char *message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void check(int status, const char *operation) {
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
    }
}

// Pillow uses normalized 22-bit weights and rounds after each separable pass.
// https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
constexpr int kPrecision = 22;
struct Tap {
    int begin;
    std::vector<int> weights;
};

std::vector<Tap> coefficients(int source, int target) {
    std::vector<Tap> taps(target);
    const double scale = double(source) / target, support = std::max(1.0, scale);
    for (int i = 0; i < target; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, int(center - support + 0.5));
        const int hi = std::min(source, int(center + support + 0.5));
        auto &tap = taps[i];
        tap.begin = lo;
        tap.weights.resize(hi - lo);
        std::vector<double> weights(hi - lo);
        double total = 0;
        for (int j = lo; j < hi; ++j) {
            weights[j - lo] = std::max(0.0, 1.0 - std::abs((j + 0.5 - center) / support));
            total += weights[j - lo];
        }
        for (int j = lo; j < hi; ++j) {
            tap.weights[j - lo] = int(weights[j - lo] / total * (1 << kPrecision) + 0.5);
        }
    }
    return taps;
}

class Resize {
    struct Plan {
        std::vector<Tap> x, y;
    };
    std::map<std::pair<int, int>, Plan> plans;
    std::vector<uint8_t> scratch;
#if defined(__ARM_NEON)
    // Interpolate neighboring rows at quarter-pixel offsets, rounding half up.
    static uint8x16_t blend31(uint8x16_t first_pixel, uint8x16_t second_pixel) {
        auto lo =
            vaddw_u8(vmull_u8(vget_low_u8(first_pixel), vdup_n_u8(3)), vget_low_u8(second_pixel));
        auto hi =
            vaddw_u8(vmull_u8(vget_high_u8(first_pixel), vdup_n_u8(3)), vget_high_u8(second_pixel));
        return vcombine_u8(vshrn_n_u16(vaddq_u16(lo, vdupq_n_u16(2)), 2),
                           vshrn_n_u16(vaddq_u16(hi, vdupq_n_u16(2)), 2));
    }

    void twice(const uint8_t *rgb, int8_t *output) {
        // Exact 2x bilinear fast path, retaining horizontal then vertical rounding.
        constexpr int source_width = kWidth / 2, source_height = kHeight / 2;
        scratch.resize(source_height * kWidth * 3);
        for (int y = 0; y < source_height; ++y) {
            const auto *src = rgb + y * source_width * 3;
            auto *dst = scratch.data() + y * kWidth * 3;
            std::memcpy(dst, src, 3);
            std::memcpy(dst + (kWidth - 1) * 3, src + (source_width - 1) * 3, 3);
            for (int x = 0; x < source_width - 1; ++x) {
                for (int channel = 0; channel < 3; ++channel) {
                    const int first_pixel = src[x * 3 + channel],
                              second_pixel = src[(x + 1) * 3 + channel];
                    dst[(2 * x + 1) * 3 + channel] =
                        uint8_t((3 * first_pixel + second_pixel + 2) >> 2);
                    dst[(2 * x + 2) * 3 + channel] =
                        uint8_t((first_pixel + 3 * second_pixel + 2) >> 2);
                }
            }
        }
        const auto offset = vdupq_n_u8(128);
        for (int x = 0; x < kWidth; x += 16) {
            auto first = vld3q_u8(scratch.data() + x * 3);
            auto last = vld3q_u8(scratch.data() + ((source_height - 1) * kWidth + x) * 3);
            for (int channel = 0; channel < 3; ++channel) {
                vst1q_s8(output + channel * kPixels + x,
                         vreinterpretq_s8_u8(vsubq_u8(first.val[channel], offset)));
                vst1q_s8(output + channel * kPixels + (kHeight - 1) * kWidth + x,
                         vreinterpretq_s8_u8(vsubq_u8(last.val[channel], offset)));
            }
        }
        for (int y = 0; y < source_height - 1; ++y) {
            for (int x = 0; x < kWidth; x += 16) {
                auto first_pixel = vld3q_u8(scratch.data() + (y * kWidth + x) * 3);
                auto second_pixel = vld3q_u8(scratch.data() + ((y + 1) * kWidth + x) * 3);
                for (int channel = 0; channel < 3; ++channel) {
                    vst1q_s8(
                        output + channel * kPixels + (2 * y + 1) * kWidth + x,
                        vreinterpretq_s8_u8(vsubq_u8(
                            blend31(first_pixel.val[channel], second_pixel.val[channel]), offset)));
                    vst1q_s8(
                        output + channel * kPixels + (2 * y + 2) * kWidth + x,
                        vreinterpretq_s8_u8(vsubq_u8(
                            blend31(second_pixel.val[channel], first_pixel.val[channel]), offset)));
                }
            }
        }
    }
#endif
  public:
    // Plans and scratch capacity are retained for recurring crop dimensions.
    void run(const uint8_t *rgb, int width, int height, int8_t *output) {
#if defined(__ARM_NEON)
        if (width == kWidth / 2 && height == kHeight / 2) {
            twice(rgb, output);
            return;
        }
#endif
        auto key = std::make_pair(width, height);
        auto it = plans.find(key);
        if (it == plans.end()) {
            it =
                plans.emplace(key, Plan{coefficients(width, kWidth), coefficients(height, kHeight)})
                    .first;
        }
        const auto &plan = it->second;
        scratch.resize(size_t(height) * kWidth * 3);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const auto &tap = plan.x[x];
                int sums[3] = {1 << (kPrecision - 1), 1 << (kPrecision - 1), 1 << (kPrecision - 1)};
                for (size_t k = 0; k < tap.weights.size(); ++k) {
                    const auto *src = rgb + (size_t(y) * width + tap.begin + k) * 3;
                    for (int channel = 0; channel < 3; ++channel) {
                        sums[channel] += src[channel] * tap.weights[k];
                    }
                }
                for (int channel = 0; channel < 3; ++channel) {
                    scratch[(size_t(y) * kWidth + x) * 3 + channel] =
                        uint8_t(sums[channel] >> kPrecision);
                }
            }
        }
        // Fuse vertical filtering with the signed CHW layout conversion.
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const auto &tap = plan.y[y];
                int sums[3] = {1 << (kPrecision - 1), 1 << (kPrecision - 1), 1 << (kPrecision - 1)};
                for (size_t k = 0; k < tap.weights.size(); ++k) {
                    const auto *src = scratch.data() + ((tap.begin + k) * kWidth + x) * 3;
                    for (int channel = 0; channel < 3; ++channel) {
                        sums[channel] += src[channel] * tap.weights[k];
                    }
                }
                for (int channel = 0; channel < 3; ++channel) {
                    output[channel * kPixels + y * kWidth + x] =
                        int8_t((sums[channel] >> kPrecision) - 128);
                }
            }
        }
    }
};

#ifdef OSNET_UCP
using Packed = hbDNNPackedHandle_t;
using TaskHandle = hbUCPTaskHandle_t;
constexpr auto release_task = hbUCPReleaseTask;
#else
using Packed = hbPackedDNNHandle_t;
using TaskHandle = hbDNNTaskHandle_t;
constexpr auto release_task = hbDNNReleaseTask;
#endif

// An SDK failure may leave a live task even when submission did not finish.
struct Task {
    TaskHandle handle{};
    Task() = default;
    Task(const Task &) = delete;
    Task &operator=(const Task &) = delete;
    ~Task() {
        if (handle) {
            release_task(handle);
        }
    }
    void release() { check(release_task(std::exchange(handle, nullptr)), "release task"); }
};

void validate_shape(const hbDNNTensorProperties &properties, bool input) {
    const auto &shape = properties.validShape;
    const int rank = shape.numDimensions;
    require(rank > 0 && size_t(rank) <= std::size(shape.dimensionSize), "Invalid tensor rank");
    require(shape.dimensionSize[0] == 1, "Expected batch one");
    require(properties.quantiType == NONE, "Expected unquantized external tensor");
    require(properties.alignedByteSize > 0 &&
                size_t(properties.alignedByteSize) <= size_t(std::numeric_limits<int>::max()),
            "Invalid tensor capacity");
    if (input) {
#ifdef OSNET_UCP
        require(properties.tensorType == HB_DNN_TENSOR_TYPE_F32, "Expected F32 featuremap input");
        constexpr int expected[] = {1, 3, kHeight, kWidth};
#else
        require(properties.tensorType == HB_DNN_IMG_TYPE_RGB, "Expected RGB input");
        constexpr int expected[] = {1, kHeight, kWidth, 3};
#endif
        require(rank == 4 &&
                    std::equal(std::begin(expected), std::end(expected), shape.dimensionSize),
                "Unexpected OSNet input shape");
    } else {
        require(properties.tensorType == HB_DNN_TENSOR_TYPE_F32, "Expected F32 embedding");
        int count = 1;
        for (int axis = 0; axis < rank; ++axis) {
            const int extent = shape.dimensionSize[axis];
            require(extent > 0 && extent <= kDimensions / count, "Invalid output extent");
            count *= extent;
        }
        require(count == kDimensions, "Expected 512 output values");
    }
#ifdef OSNET_UCP
    // Check each padded row/plane before using the SDK byte strides for offsets.
    const size_t capacity = properties.alignedByteSize;
    size_t span = sizeof(float);
    require(capacity >= span, "Truncated F32 tensor");
    for (int axis = rank - 1; axis >= 0; --axis) {
        const size_t steps = shape.dimensionSize[axis] - 1;
        require(properties.stride[axis] > 0, "Missing tensor stride");
        const size_t stride = properties.stride[axis];
        if (steps != 0) {
            require(stride >= span && stride <= (capacity - span) / steps, "Invalid tensor stride");
            span += steps * stride;
        }
    }
#else
    // X5 RGB is a dense planar payload despite its NHWC shape metadata.
    require(properties.alignedByteSize == (input ? 3 * kPixels : int(sizeof(Feature))),
            "Unexpected X5 tensor padding");
    require(properties.alignedShape.numDimensions == rank &&
                std::equal(shape.dimensionSize, shape.dimensionSize + rank,
                           properties.alignedShape.dimensionSize),
            "Expected a dense X5 tensor");
#endif
}
} // namespace

struct OSNet::Impl {
    Packed packed{};
    hbDNNHandle_t handle{};
    hbDNNTensor input{}, output{};
    bool core_zero = false;
    Resize resize;
#ifdef OSNET_UCP
    std::array<size_t, kDimensions> offsets{};
#endif

    ~Impl() {
#ifdef OSNET_UCP
        if (output.sysMem.virAddr) {
            hbUCPFree(&output.sysMem);
        }
        if (input.sysMem.virAddr) {
            hbUCPFree(&input.sysMem);
        }
#else
        if (output.sysMem[0].virAddr) {
            hbSysFreeMem(&output.sysMem[0]);
        }
        if (input.sysMem[0].virAddr) {
            hbSysFreeMem(&input.sysMem[0]);
        }
#endif
        if (packed) {
            hbDNNRelease(packed);
        }
    }

    void allocate() {
#ifdef OSNET_UCP
        // Flatten only valid values. Padding between dimensions is SDK-owned.
        const auto &props = output.properties;
        for (int index = 0; index < kDimensions; ++index) {
            int remaining = index;
            for (int axis = props.validShape.numDimensions - 1; axis >= 0; --axis) {
                const int extent = props.validShape.dimensionSize[axis];
                offsets[index] += (remaining % extent) * props.stride[axis];
                remaining /= extent;
            }
        }
        check(hbUCPMallocCached(&input.sysMem, input.properties.alignedByteSize, 0),
              "allocate input");
        check(hbUCPMallocCached(&output.sysMem, output.properties.alignedByteSize, 0),
              "allocate output");
        std::memset(input.sysMem.virAddr, 0, input.properties.alignedByteSize);
#else
        check(hbSysAllocCachedMem(&input.sysMem[0], input.properties.alignedByteSize),
              "allocate input");
        check(hbSysAllocCachedMem(&output.sysMem[0], output.properties.alignedByteSize),
              "allocate output");
#endif
    }
};

OSNet::OSNet(const OSNetConfig &config) : impl_(std::make_unique<Impl>()) {
    // Impl already owns each successful allocation if a later SDK call fails.
    auto &session = *impl_;
    session.core_zero = config.core_zero;
    const char *path = config.model_path.c_str();
    check(hbDNNInitializeFromFiles(&session.packed, &path, 1), "load model");
    const char **names = nullptr;
    int count = 0;
    check(hbDNNGetModelNameList(&names, &count, session.packed), "model names");
    require(count == 1 && names && names[0], "Expected one named model");
    check(hbDNNGetModelHandle(&session.handle, session.packed, names[0]), "model handle");
    check(hbDNNGetInputCount(&count, session.handle), "input count");
    require(count == 1, "Expected one input");
    check(hbDNNGetOutputCount(&count, session.handle), "output count");
    require(count == 1, "Expected one output");
    check(hbDNNGetInputTensorProperties(&session.input.properties, session.handle, 0),
          "input metadata");
    check(hbDNNGetOutputTensorProperties(&session.output.properties, session.handle, 0),
          "output metadata");
    validate_shape(session.input.properties, true);
    validate_shape(session.output.properties, false);
    session.allocate();
}

OSNet::~OSNet() = default;

PreparedInput OSNet::preprocess(const Crop &crop) {
    require(crop.width > 0 && crop.width <= 16384 && crop.height > 0 && crop.height <= 16384 &&
                crop.rgb.size() == size_t(crop.width) * crop.height * 3,
            "Invalid RGB crop");
    PreparedInput prepared;
    prepared.planes.resize(kPixels * 3);
    impl_->resize.run(crop.rgb.data(), crop.width, crop.height, prepared.planes.data());
#ifdef OSNET_UCP
    // S-series graphs expect ImageNet normalization outside the compiled model.
    constexpr float mean[] = {.485f, .456f, .406f};
    constexpr float stddev[] = {.229f, .224f, .225f};
    prepared.normalized.resize(kPixels * 3);
    for (int channel = 0; channel < 3; ++channel) {
        for (int pixel = 0; pixel < kPixels; ++pixel) {
            const int index = channel * kPixels + pixel;
            const float rgb = (prepared.planes[index] + 128) / 255.0f;
            prepared.normalized[index] = (rgb - mean[channel]) / stddev[channel];
        }
    }
#endif
    return prepared;
}

Feature OSNet::infer(const PreparedInput &prepared) {
    auto &input = impl_->input;
    auto &output = impl_->output;
    Feature result;
    Task task;
    require(prepared.planes.size() == kPixels * 3, "Invalid RGB plane length");
#ifdef OSNET_UCP
    require(prepared.normalized.size() == kPixels * 3, "Invalid F32 input length");
    auto *base = static_cast<uint8_t *>(input.sysMem.virAddr);
    const auto &stride = input.properties.stride;
    for (int channel = 0; channel < 3; ++channel) {
        for (int row = 0; row < kHeight; ++row) {
            auto *dest = base + channel * stride[1] + row * stride[2];
            const auto *src = prepared.normalized.data() + channel * kPixels + row * kWidth;
            if (stride[3] == sizeof(float)) {
                std::memcpy(dest, src, kWidth * sizeof(float));
            } else {
                for (int column = 0; column < kWidth; ++column) {
                    std::memcpy(dest + column * stride[3], src + column, sizeof(float));
                }
            }
        }
    }
    check(hbUCPMemFlush(&input.sysMem, HB_SYS_MEM_CACHE_CLEAN), "flush input");
    check(hbDNNInferV2(&task.handle, &output, &input, impl_->handle), "create inference");
    hbUCPSchedParam schedule;
    HB_UCP_INITIALIZE_SCHED_PARAM(&schedule);
    schedule.backend = impl_->core_zero ? HB_UCP_BPU_CORE_0 : HB_UCP_BPU_CORE_ANY;
    schedule.priority = 0;
    check(hbUCPSubmitTask(task.handle, &schedule), "submit inference");
    check(hbUCPWaitTaskDone(task.handle, 10000), "wait inference");
    task.release();
    check(hbUCPMemFlush(&output.sysMem, HB_SYS_MEM_CACHE_INVALIDATE), "invalidate output");
    const auto *bytes = static_cast<const uint8_t *>(output.sysMem.virAddr);
    for (int index = 0; index < kDimensions; ++index) {
        std::memcpy(&result[index], bytes + impl_->offsets[index], sizeof(float));
    }
#else
    std::memcpy(input.sysMem[0].virAddr, prepared.planes.data(), prepared.planes.size());
    check(hbSysFlushMem(&input.sysMem[0], HB_SYS_MEM_CACHE_CLEAN), "flush input");
    hbDNNInferCtrlParam control;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&control);
    control.bpuCoreId = impl_->core_zero ? HB_BPU_CORE_0 : HB_BPU_CORE_ANY;
    auto *out = &output;
    check(hbDNNInfer(&task.handle, &out, &input, impl_->handle, &control), "infer");
    check(hbDNNWaitTaskDone(task.handle, 10000), "wait for inference");
    task.release();
    check(hbSysFlushMem(&output.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE), "invalidate output");
    std::memcpy(result.data(), output.sysMem[0].virAddr, kDimensions * sizeof(float));
#endif
    return result;
}

Feature OSNet::postprocess(Feature raw) const {
    float sum = 0;
    for (float value : raw) {
        sum += value * value;
    }
    require(std::isfinite(sum), "Non-finite feature norm");
    const float divisor = std::max(std::sqrt(sum), 1e-12f);
    for (float &value : raw) {
        value /= divisor;
    }
    return raw;
}

Feature OSNet::predict(const Crop &crop) {
    const auto prepared = preprocess(crop);
    return postprocess(infer(prepared));
}
} // namespace osnet
