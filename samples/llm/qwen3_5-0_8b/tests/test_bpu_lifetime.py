"""Exercise the actual dlopen and teardown paths with a host-only libdnn."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CPP = Path(__file__).resolve().parents[1] / "runtime/cpp"

# Only the SDK types and entry points used by mtmd-bpu.cpp are needed.
SDK = r"""
#include <cstdint>
using hbPackedDNNHandle_t = void *;
using hbDNNHandle_t = void *;
using hbDNNTaskHandle_t = void *;
struct Shape { int32_t numDimensions, dimensionSize[4]; };
struct hbDNNTensorProperties {
    Shape validShape, alignedShape;
    int stride[4], alignedByteSize, tensorType, tensorLayout;
};
struct Mem { void * virAddr; };
struct hbDNNTensor { hbDNNTensorProperties properties; Mem sysMem[1]; };
struct hbDNNInferCtrlParam {};
#define HB_DNN_INITIALIZE_INFER_CTRL_PARAM(p) ((void)(p))
enum { HB_DNN_TENSOR_TYPE_F32, HB_DNN_LAYOUT_NHWC, HB_SYS_MEM_CACHE_CLEAN, HB_SYS_MEM_CACHE_INVALIDATE };
extern "C" {
int hbDNNInitializeFromFiles(void **, const char **, int);
int hbDNNRelease(void *);
int hbDNNGetModelNameList(const char ***, int *, void *);
int hbDNNGetModelHandle(void **, void *, const char *);
int hbDNNGetInputCount(int *, void *);
int hbDNNGetOutputCount(int *, void *);
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *, void *, int);
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *, void *, int);
int hbSysAllocCachedMem(Mem *, int);
int hbSysFreeMem(Mem *);
int hbSysFlushMem(Mem *, int);
const char * hbDNNGetErrorDesc(int);
int hbDNNInfer(void **, hbDNNTensor **, hbDNNTensor *, void *, hbDNNInferCtrlParam *);
int hbDNNWaitTaskDone(void *, int);
int hbDNNReleaseTask(void *);
}
"""

LIB = r"""
#include "dnn/hb_dnn.h"
#include <cstdio>
#include <cstdlib>
static void event(char ch) {
    auto f = fopen("events", "a");
    fputc(ch, f);
    fclose(f);
}
int hbDNNInitializeFromFiles(void **p, const char **path, int) {
    if (**path == '!') return 1;
    *p = malloc(1); event('P'); return 0;
}
int hbDNNRelease(void *p) { free(p); event('R'); return 0; }
int hbDNNGetModelNameList(const char ***names, int *n, void *) {
    static const char *name = "test";
    *names = &name; *n = 1; return 0;
}
int hbDNNGetModelHandle(void **h, void *p, const char *) { *h = p; return 0; }
int hbDNNGetInputCount(int *n, void *) { *n = 1; return 0; }
int hbDNNGetOutputCount(int *n, void *) { *n = 1; return 0; }
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *p, void *, int) {
    p->validShape = {4, {1, 3, 1, 1}};
    p->alignedByteSize = 12;
    return 0;
}
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *p, void *h, int i) {
    return hbDNNGetInputTensorProperties(p, h, i);
}
int hbSysAllocCachedMem(Mem *m, int bytes) {
    static int calls = 0;
    if (++calls == atoi(getenv("FAIL_ALLOC"))) return 1;
    m->virAddr = malloc(bytes); event('A'); return 0;
}
int hbSysFreeMem(Mem *m) { free(m->virAddr); event('F'); return 0; }
int hbSysFlushMem(Mem *, int) { return 0; }
const char * hbDNNGetErrorDesc(int) { return "test"; }
int hbDNNInfer(void **, hbDNNTensor **, hbDNNTensor *, void *, hbDNNInferCtrlParam *) { return 0; }
int hbDNNWaitTaskDone(void *, int) { return 0; }
int hbDNNReleaseTask(void *) { return 0; }
"""

MAIN = r"""
#include "mtmd-bpu.h"
#include <cstdio>
extern "C" int __real_dlclose(void *);
extern "C" int __wrap_dlclose(void *lib) {
    int rc = __real_dlclose(lib);
    auto f = fopen("events", "a");
    fputc(rc ? '?' : 'C', f);
    fclose(f);
    return rc;
}
int main() {
    auto *v = mtmd_bpu_vit::get();
    if (mtmd_bpu_vit::get() != v) return 2;
    return v ? 0 : 1;
}
"""


@unittest.skipUnless(sys.platform == "linux" and shutil.which("g++"), "Linux g++ required")
class Lifetime(unittest.TestCase):
    def test_release_before_dlclose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dnn").mkdir()
            (root / "dnn/hb_dnn.h").write_text(SDK)
            (root / "dnn/hb_dnn_status.h").touch()
            (root / "mtmd-impl.h").write_text(
                "#include <cstdio>\n#define LOG_ERR(...) fprintf(stderr, __VA_ARGS__)\n"
                "#define LOG_INF LOG_ERR\n#define LOG_DBG LOG_ERR\n"
            )
            (root / "sdk.cpp").write_text(LIB)
            (root / "main.cpp").write_text(MAIN)
            cc = ["g++", "-std=c++14", "-Wall", "-Wextra", "-Werror", "-I.", "-I", CPP]
            subprocess.run([*cc, "-shared", "-fPIC", "sdk.cpp", "-o", "libdnn.so"], cwd=root, check=True)
            subprocess.run([*cc, "-DMTMD_USE_BPU", CPP / "mtmd-bpu.cpp", "main.cpp",
                            "-Wl,--wrap=dlclose", "-ldl", "-o", "check"], cwd=root, check=True)
            # P/R = packed handle, A/F = allocated memory, C = successful dlclose.
            for files, fail_at, expected in [
                ("a,b", 0, "PAAPAAFFFFRRC"),
                ("!", 0, "C"),
                ("a,!", 0, "PAAFFRC"),
                ("a", 1, "PRC"),
                ("a", 2, "PAFRC"),
                ("a,b", 4, "PAAPAFFFRRC"),
            ]:
                with self.subTest(files=files, fail_at=fail_at):
                    events = root / "events"
                    events.write_text("")
                    env = dict(os.environ, LD_LIBRARY_PATH=tmp, MTMD_BPU_VIT=files, FAIL_ALLOC=str(fail_at))
                    result = subprocess.run(["./check"], env=env, cwd=root, capture_output=True)
                    self.assertEqual(result.returncode, 0 if expected == "PAAPAAFFFFRRC" else 1, result.stderr)
                    self.assertEqual(events.read_text(), expected)
