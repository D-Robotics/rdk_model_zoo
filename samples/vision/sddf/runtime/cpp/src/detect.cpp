#include "detect.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <dnn/hb_dnn.h>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace sddf {
namespace {
constexpr int size = 640, classes = 87, bytes = size * size * 3 / 2;
constexpr std::array<int, 3> strides{8, 16, 32};

void check(int status, const char *message) {
    if (status) throw std::runtime_error(std::string(message) + ": " + std::to_string(status));
}

void require(bool ok, const char *what) {
    if (!ok) throw std::invalid_argument(what);
}

bool shape(const hbDNNTensorProperties &p, std::array<int, 4> dims) {
    return p.validShape.numDimensions == 4 && p.alignedShape.numDimensions == 4 &&
           std::equal(dims.begin(), dims.end(), p.validShape.dimensionSize) &&
           std::equal(dims.begin(), dims.end(), p.alignedShape.dimensionSize);
}

struct Task {
    hbDNNTaskHandle_t handle{};
    ~Task() { if (handle) hbDNNReleaseTask(handle); }
};

float expectation(const float *p) {
    float peak = *std::max_element(p, p + 16);
    float sum = 0, total = 0;
    for (int i = 0; i < 16; ++i) {
        float v = std::exp(p[i] - peak);
        sum += v;
        total += i * v;
    }
    return total / sum;
}
}  // namespace

struct SDDFDetector::Impl {
    hbPackedDNNHandle_t pack{};
    hbDNNHandle_t model{};
    hbDNNTensor input{};
    std::array<hbDNNTensor, 6> out{};
    std::array<int, 6> slots{};
    ~Impl() {
        for (auto &t : out) if (t.sysMem[0].virAddr) hbSysFreeMem(t.sysMem);
        if (input.sysMem[0].virAddr) hbSysFreeMem(input.sysMem);
        if (pack) hbDNNRelease(pack);
    }

    void load(const char *path) {
        check(hbDNNInitializeFromFiles(&pack, &path, 1), "load BIN");
        const char **names = nullptr;
        int count = 0;
        check(hbDNNGetModelNameList(&names, &count, pack), "model list");
        require(count == 1, "Expected one graph");
        check(hbDNNGetModelHandle(&model, pack, names[0]), "open graph");
        check(hbDNNGetInputCount(&count, model), "input count");
        require(count == 1, "Expected one input");
        const char *name = nullptr;
        check(hbDNNGetInputName(&name, model, 0), "input name");
        check(hbDNNGetInputTensorProperties(&input.properties, model, 0), "input metadata");
        const auto &ip = input.properties;
        require(std::string(name) == "images" && ip.tensorType == HB_DNN_IMG_TYPE_NV12 &&
                ip.tensorLayout == HB_DNN_LAYOUT_NCHW && shape(ip, {1, 3, size, size}) &&
                static_cast<int64_t>(ip.alignedByteSize) == bytes && ip.quantiType == NONE,
                "Expected 640x640 NV12");
        check(hbSysAllocCachedMem(input.sysMem, bytes), "allocate input");
        check(hbDNNGetOutputCount(&count, model), "output count");
        require(count == 6, "Expected six SDDF heads");
        slots.fill(-1);
        for (int i = 0; i < count; ++i) {
            auto &p = out[i].properties;
            check(hbDNNGetOutputName(&name, model, i), "output name");
            check(hbDNNGetOutputTensorProperties(&p, model, i), "output metadata");
            int slot = -1;
            for (int j = 0; j < 6; ++j) {
                if ((j < 3 ? "logits_" : "dist_") + std::to_string(strides[j % 3]) == name) slot = j;
            }
            require(slot >= 0 && slots[slot] < 0, "Unexpected or duplicate output name");
            slots[slot] = i;
            const int n = size / strides[slot % 3];
            const bool cls = slot < 3;
            std::array<int, 4> dims = cls ? std::array<int, 4>{1, classes, n, n}
                                          : std::array<int, 4>{1, n, n, 64};
            // INT16 builds tag HWC distance tensors as NCHW. Require exact dimensions
            // and contiguous byte strides for every axis before decoding them.
            require(shape(p, dims) && p.tensorType == HB_DNN_TENSOR_TYPE_F32 &&
                    (p.tensorLayout == HB_DNN_LAYOUT_NCHW || (!cls && p.tensorLayout == HB_DNN_LAYOUT_NHWC)) &&
                    p.quantiType == NONE, "Unexpected head shape, type or layout");
            int64_t capacity = sizeof(float);
            for (int d = 3; d >= 0; --d) {
                require(static_cast<int64_t>(p.stride[d]) == capacity, "Non-contiguous SDDF head");
                capacity *= dims[d];
            }
            require(static_cast<int64_t>(p.alignedByteSize) == capacity, "Invalid SDDF head size");
            check(hbSysAllocCachedMem(out[i].sysMem, static_cast<int>(capacity)), "allocate output");
        }
    }
};

SDDFDetector::SDDFDetector(const std::string &path, float threshold)
    : impl_(std::make_unique<Impl>()), threshold_(threshold) {
    require(threshold > 0 && threshold < 1, "Invalid score threshold");
    impl_->load(path.c_str());
}

SDDFDetector::~SDDFDetector() = default;

PreparedInput SDDFDetector::preprocess(const cv::Mat &image) {
    require(!image.empty() && image.type() == CV_8UC3, "Expected BGR image");
    double scale = double(size) / std::max(image.cols, image.rows);
    int w = std::max(1, int(image.cols * scale)), h = std::max(1, int(image.rows * scale));
    int left = (size - w) / 2, top = (size - h) / 2;
    cv::Mat canvas(size, size, CV_8UC3, cv::Scalar::all(114));
    cv::resize(image, canvas(cv::Rect(left, top, w, h)), {w, h}, 0, 0,
               scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    cv::Mat ycc, planes[3], u, v;
    cv::cvtColor(canvas, ycc, cv::COLOR_BGR2YCrCb);
    cv::split(ycc, planes);
    cv::resize(planes[2], u, {size/2, size/2}, 0, 0, cv::INTER_AREA);
    cv::resize(planes[1], v, {size/2, size/2}, 0, 0, cv::INTER_AREA);
    PreparedInput input{std::vector<unsigned char>(bytes), {image.cols, image.rows, w, h, left, top}};
    auto *dst = input.nv12.data();
    std::memcpy(dst, planes[0].data, size * size);
    for (int i = 0; i < size * size / 4; ++i) {
        dst[size*size + 2*i] = u.data[i];
        dst[size*size + 2*i + 1] = v.data[i];
    }
    return input;
}

RawOutputs SDDFDetector::infer(const PreparedInput &input) {
    require(input.nv12.size() == static_cast<size_t>(bytes), "Invalid NV12 length");
    auto &m = *impl_;
    std::memcpy(m.input.sysMem->virAddr, input.nv12.data(), bytes);
    check(hbSysFlushMem(m.input.sysMem, HB_SYS_MEM_CACHE_CLEAN), "upload");
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    Task task;
    auto *outputs = m.out.data();
    check(hbDNNInfer(&task.handle, &outputs, &m.input, m.model, &ctrl), "submit");
    check(hbDNNWaitTaskDone(task.handle, 0), "wait");
    RawOutputs result;
    for (int j = 0; j < 6; ++j) {
        auto &t = m.out[m.slots[j]];
        check(hbSysFlushMem(t.sysMem, HB_SYS_MEM_CACHE_INVALIDATE), "download");
        auto *ptr = static_cast<float *>(t.sysMem->virAddr);
        auto &v = j < 3 ? result.logits[j] : result.distances[j-3];
        v.assign(ptr, ptr + t.properties.alignedByteSize / sizeof(float));
    }
    return result;
}

Results SDDFDetector::postprocess(const RawOutputs &raw, const Geometry &g) const {
    require(g.w > 0 && g.h > 0 && g.width > 0 && g.height > 0, "Invalid geometry");
    const float cutoff = std::log(threshold_ / (1 - threshold_));
    Results candidates, result;
    auto higher = [](const Detection &a, const Detection &b) { return a.score > b.score; };
    for (int k = 0; k < 3; ++k) {
        const int s = strides[k], n = size / s, cells = n*n;
        require(raw.logits[k].size() == size_t(classes*cells) &&
                raw.distances[k].size() == size_t(64*cells), "Invalid head length");
        for (int i = 0; i < cells; ++i) {
            bool decoded = false;
            cv::Rect2d box;
            for (int c = 0; c < classes; ++c) {
                const float logit = raw.logits[k][c*cells + i];
                if (!(logit > cutoff)) continue;
                float score = 1.f / (1.f + std::exp(-logit));
                if (score <= threshold_) continue;
                if (!decoded) {
                    const float *p = raw.distances[k].data() + i*64;
                    const double x = i%n + 0.5, y = i/n + 0.5;
                    const double sx = double(g.width)/g.w, sy = double(g.height)/g.h;
                    double x1 = ((x - expectation(p))*s - g.left)*sx;
                    double y1 = ((y - expectation(p+16))*s - g.top)*sy;
                    double x2 = ((x + expectation(p+32))*s - g.left)*sx;
                    double y2 = ((y + expectation(p+48))*s - g.top)*sy;
                    box = {x1, y1, x2-x1, y2-y1};
                    decoded = true;
                }
                candidates.push_back({c, score, box});
            }
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), higher);
    if (candidates.size() > 30000) candidates.resize(30000);
    for (int c = 0; c < classes; ++c) {
        std::vector<cv::Rect2d> boxes;
        std::vector<float> scores;
        for (auto &d : candidates) if (d.class_id == c) {
            boxes.push_back(d.box);
            scores.push_back(d.score);
        }
        std::vector<int> kept;
        cv::dnn::NMSBoxes(boxes, scores, threshold_, 0.7f, kept);
        for (int i : kept) {
            auto &b = boxes[i];
            auto clip = [](double x, int lim) { return std::clamp(x, 0., double(lim)); };
            double x = clip(b.x, g.width), y = clip(b.y, g.height);
            result.push_back({c, scores[i], {x, y, clip(b.br().x, g.width)-x, clip(b.br().y, g.height)-y}});
        }
    }
    std::stable_sort(result.begin(), result.end(), higher);
    if (result.size() > 300) result.resize(300);
    return result;
}

Results SDDFDetector::predict(const cv::Mat &image) {
    auto input = preprocess(image);
    return postprocess(infer(input), input.geometry);
}
}  // namespace sddf
