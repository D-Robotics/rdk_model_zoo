#include "mtmd-bpu.h"
#include "mtmd-impl.h"

#if defined(MTMD_USE_BPU)

#include "dnn/hb_dnn.h"
#include "dnn/hb_dnn_status.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

// resolved at run time so the binary also starts on machines without the BPU runtime
#define BPU_FUNCS(X) \
    X(hbDNNInitializeFromFiles) X(hbDNNRelease) X(hbDNNGetModelNameList) X(hbDNNGetModelHandle) X(hbDNNGetInputCount) \
    X(hbDNNGetOutputCount) X(hbDNNGetInputTensorProperties) X(hbDNNGetOutputTensorProperties) X(hbDNNInfer) \
    X(hbDNNWaitTaskDone) X(hbDNNReleaseTask) X(hbDNNGetErrorDesc) X(hbSysAllocCachedMem) X(hbSysFreeMem) X(hbSysFlushMem)

struct bpu_api {
#define X(f) decltype(&::f) f = nullptr;
    BPU_FUNCS(X)
#undef X
    void * h = nullptr;
    bpu_api() = default;
    bpu_api(const bpu_api &) = delete;
    bpu_api & operator=(const bpu_api &) = delete;

    ~bpu_api() {
        if (h) {
            dlclose(h);
        }
    }

    bool load() {
        h = dlopen("libdnn.so", RTLD_NOW | RTLD_GLOBAL);
        if (!h) {
            LOG_ERR("bpu: %s\n", dlerror());
            return false;
        }
#define X(f) f = (decltype(f)) dlsym(h, #f); if (!f) { LOG_ERR("bpu: libdnn.so has no %s\n", #f); return false; }
        BPU_FUNCS(X)
#undef X
        return true;
    }
};

struct bpu_model {
    int w = 0, h = 0;
    std::string   name;
    hbDNNHandle_t handle = nullptr;
    hbDNNTensor   in  = {};
    hbDNNTensor   out = {};
};

struct mtmd_bpu_vit::impl {
    bpu_api api;
    std::vector<hbPackedDNNHandle_t> packed_handles;
    std::vector<bpu_model> models;
    std::mutex mtx; // tensors are shared between calls

    void release_all() {
        for (auto & m : models) {
            if (api.hbSysFreeMem && m.in.sysMem[0].virAddr) {
                api.hbSysFreeMem(&m.in.sysMem[0]);
                m.in.sysMem[0] = {};
            }
            if (api.hbSysFreeMem && m.out.sysMem[0].virAddr) {
                api.hbSysFreeMem(&m.out.sysMem[0]);
                m.out.sysMem[0] = {};
            }
        }
        models.clear();
        for (auto packed : packed_handles) {
            if (api.hbDNNRelease && packed) {
                api.hbDNNRelease(packed);
            }
        }
        packed_handles.clear();
    }

    ~impl() {
        release_all();
    }

    const bpu_model * find(int w, int h) const {
        for (const auto & m : models) {
            if (m.w == w && m.h == h) {
                return &m;
            }
        }
        return nullptr;
    }

    bool check(int32_t ret, const char * what) const {
        if (ret != 0) {
            LOG_ERR("bpu: %s failed: %d (%s)\n", what, ret, api.hbDNNGetErrorDesc(ret));
        }
        return ret == 0;
    }

    bool init(const char * files) {
        if (!api.load()) {
            return false;
        }
        std::stringstream ss(files);
        std::string f;
        while (std::getline(ss, f, ',')) {
            if (f.empty()) {
                continue;
            }
            const char * path = f.c_str();
            hbPackedDNNHandle_t packed = nullptr;
            const char ** names = nullptr;
            int32_t n = 0;
            if (!check(api.hbDNNInitializeFromFiles(&packed, &path, 1), path)) {
                return false;
            }
            packed_handles.push_back(packed);
            if (!check(api.hbDNNGetModelNameList(&names, &n, packed), "hbDNNGetModelNameList")) {
                return false;
            }
            for (int32_t i = 0; i < n; i++) {
                if (!add(packed, names[i])) {
                    return false;
                }
            }
        }
        return !models.empty();
    }

    bool add(hbPackedDNNHandle_t packed, const char * name) {
        bpu_model m;
        m.name = name;
        int32_t n_in = 0, n_out = 0;
        if (!check(api.hbDNNGetModelHandle(&m.handle, packed, name), "hbDNNGetModelHandle") ||
            !check(api.hbDNNGetInputCount(&n_in, m.handle), "hbDNNGetInputCount") ||
            !check(api.hbDNNGetOutputCount(&n_out, m.handle), "hbDNNGetOutputCount") ||
            !check(api.hbDNNGetInputTensorProperties(&m.in.properties, m.handle, 0), "input properties") ||
            !check(api.hbDNNGetOutputTensorProperties(&m.out.properties, m.handle, 0), "output properties")) {
            return false;
        }
        const auto & ip = m.in.properties;
        const auto & op = m.out.properties;
        const int32_t * is = ip.validShape.dimensionSize;
        if (n_in != 1 || n_out != 1 || ip.tensorType != HB_DNN_TENSOR_TYPE_F32 || op.tensorType != HB_DNN_TENSOR_TYPE_F32 ||
            ip.validShape.numDimensions != 4 || op.validShape.numDimensions != 4 || is[1] != 3) {
            LOG_ERR("bpu: %s: expected one float NCHW input and one float NCHW output\n", name);
            return false;
        }
        // the shape checks below cannot tell a square NHWC tensor from an NCHW one, so ask the runtime
        if (ip.tensorLayout == HB_DNN_LAYOUT_NHWC || op.tensorLayout == HB_DNN_LAYOUT_NHWC) {
            LOG_ERR("bpu: %s uses NHWC tensors; compile it with input_layout_rt NCHW\n", name);
            return false;
        }
        m.h = is[2];
        m.w = is[3];
        if (!check(api.hbSysAllocCachedMem(&m.in.sysMem[0], ip.alignedByteSize), "input alloc (raise ION memory in srpi-config?)")) {
            return false;
        }
        if (!check(api.hbSysAllocCachedMem(&m.out.sysMem[0], op.alignedByteSize), "output alloc (raise ION memory in srpi-config?)")) {
            api.hbSysFreeMem(&m.in.sysMem[0]);
            m.in.sysMem[0] = {};
            return false;
        }
        LOG_INF("bpu: loaded vision encoder %s for %dx%d images\n", name, m.w, m.h);
        models.push_back(m);
        return true;
    }
};

// byte strides of a 4-D float tensor; older models report them as zero and use alignedShape instead
static void get_strides(const hbDNNTensorProperties & p, size_t st[4]) {
    if (p.stride[3] > 0) {
        for (int i = 0; i < 4; i++) {
            st[i] = p.stride[i];
        }
        return;
    }
    st[3] = sizeof(float);
    for (int i = 2; i >= 0; i--) {
        st[i] = st[i + 1] * p.alignedShape.dimensionSize[i + 1];
    }
}

// the runtime prints banners to stdout, where the answer goes
struct mute_stdout {
    int saved;
    mute_stdout() {
        fflush(stdout);
        saved = dup(STDOUT_FILENO);
        const int null = open("/dev/null", O_WRONLY);
        dup2(null, STDOUT_FILENO);
        close(null);
    }
    ~mute_stdout() {
        fflush(stdout);
        dup2(saved, STDOUT_FILENO);
        close(saved);
    }
};

mtmd_bpu_vit * mtmd_bpu_vit::get() {
    // Register the owner after loading libdnn so its SDK calls finish before
    // the library is unloaded. The public pointer is a non-owning view.
    static const auto owner = []() -> std::unique_ptr<impl> {
        const char * files = std::getenv("MTMD_BPU_VIT");
        if (!files || !*files) {
            return nullptr;
        }
        std::unique_ptr<impl> backend(new impl());
        mute_stdout mute;
        if (!backend->init(files)) {
            LOG_ERR("bpu: initialisation failed, using the CPU vision encoder\n");
            return nullptr;
        }
        return backend;
    }();
    static mtmd_bpu_vit instance = [] {
        mtmd_bpu_vit view;
        view.p = owner.get();
        return view;
    }();
    return owner ? &instance : nullptr;
}

std::pair<int, int> mtmd_bpu_vit::pick_size(int w, int h) const {
    const double want = std::log((double) std::max(w, 1) / std::max(h, 1));
    const bpu_model * best = &p->models[0];
    for (const auto & m : p->models) {
        if (std::fabs(std::log((double) m.w / m.h) - want) < std::fabs(std::log((double) best->w / best->h) - want)) {
            best = &m;
        }
    }
    return { best->w, best->h };
}

bool mtmd_bpu_vit::supports(int w, int h) const {
    return p->find(w, h) != nullptr;
}

bool mtmd_bpu_vit::encode(const float * rgb, int w, int h, int n_embd, std::vector<float> & out) {
    std::lock_guard<std::mutex> lock(p->mtx);
    const bpu_model * found = p->find(w, h);
    if (!found) {
        return false;
    }
    bpu_model & m = *const_cast<bpu_model *>(found);
    const auto & api = p->api;
    const int32_t * os = m.out.properties.validShape.dimensionSize;
    if (os[1] != n_embd) {
        LOG_ERR("bpu: %s outputs %d channels, the language model needs %d\n", m.name.c_str(), os[1], n_embd);
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    size_t st[4];
    get_strides(m.in.properties, st);
    auto * dst = (uint8_t *) m.in.sysMem[0].virAddr;
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < h; y++) {
            auto * row = (float *) (dst + c * st[1] + y * st[2]);
            const float * src = rgb + (size_t) y * w * 3 + c;
            for (int x = 0; x < w; x++) {
                row[x] = src[x * 3];
            }
        }
    }
    if (!p->check(api.hbSysFlushMem(&m.in.sysMem[0], HB_SYS_MEM_CACHE_CLEAN), "hbSysFlushMem (input)")) {
        return false;
    }

    hbDNNTaskHandle_t task = nullptr;
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    hbDNNTensor * outs = &m.out;
    bool ok = p->check(api.hbDNNInfer(&task, &outs, &m.in, m.handle, &ctrl), "hbDNNInfer") &&
              p->check(api.hbDNNWaitTaskDone(task, 0), "hbDNNWaitTaskDone");
    if (task) {
        api.hbDNNReleaseTask(task);
    }
    if (!ok) {
        return false;
    }
    if (!p->check(api.hbSysFlushMem(&m.out.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE), "hbSysFlushMem (output)")) {
        return false;
    }

    // [1, C, H, W] -> one row of C values per image token, tokens in raster order
    get_strides(m.out.properties, st);
    const auto * src = (const uint8_t *) m.out.sysMem[0].virAddr;
    const int oh = os[2], ow = os[3];
    out.resize((size_t) oh * ow * n_embd);
    for (int c = 0; c < n_embd; c++) {
        for (int y = 0; y < oh; y++) {
            const auto * row = (const float *) (src + c * st[1] + y * st[2]);
            for (int x = 0; x < ow; x++) {
                out[((size_t) y * ow + x) * n_embd + c] = row[x];
            }
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    LOG_DBG("bpu: image %dx%d -> %d tokens in %.0f ms\n", w, h, oh * ow, ms);
    return true;
}

#else

mtmd_bpu_vit * mtmd_bpu_vit::get() { return nullptr; }
std::pair<int, int> mtmd_bpu_vit::pick_size(int w, int h) const { return { w, h }; }
bool mtmd_bpu_vit::supports(int, int) const { return false; }
bool mtmd_bpu_vit::encode(const float *, int, int, int, std::vector<float> &) { return false; }

#endif
