// Stub libcuda / libcublas / libnvrtc for counting FERRUM's CUDA calls on a
// machine without a GPU. Memory calls are real (host memory); kernels and
// GEMMs do nothing. Results are meaningless; call counts are not.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned long long u64;
static int CTX, MOD, FN, STREAM, GRAPH, GEXEC, HANDLE, PROG;
static void *current_ctx = 0;

int cuInit(unsigned f) { return 0; }
int cuDriverGetVersion(int *v) { *v = 13000; return 0; }
int cuDeviceGetCount(int *c) { *c = 1; return 0; }
int cuDeviceGet(int *d, int o) { *d = o; return 0; }
int cuDeviceGetName(char *n, int len, int d) { strncpy(n, "FERRUM CUDA stub", len); return 0; }
int cuDeviceTotalMem_v2(size_t *b, int d) { *b = (size_t)80 << 30; return 0; }
int cuDeviceTotalMem(size_t *b, int d) { *b = (size_t)80 << 30; return 0; }
int cuMemGetInfo_v2(size_t *f, size_t *t) { *f = *t = (size_t)80 << 30; return 0; }
int cuDeviceGetAttribute(int *v, int a, int d) {
    switch (a) {
    case 1: case 2: case 3: *v = 1024; break;
    case 4: *v = 64; break;
    case 5: *v = 2147483647; break;
    case 6: case 7: *v = 65535; break;
    case 8: *v = 49152; break;
    case 10: *v = 32; break;
    case 16: *v = 108; break;
    case 75: *v = 8; break;
    case 76: *v = 0; break;
    case 36: *v = 1593000; break;  /* memory clock, kHz (A100 80GB) */
    case 37: *v = 5120; break;     /* memory bus width, bits */
    default: *v = 1;
    }
    return 0;
}
int cuCtxCreate_v2(void **c, unsigned f, int d) { *c = &CTX; current_ctx = &CTX; return 0; }
int cuCtxCreate(void **c, unsigned f, int d) { return cuCtxCreate_v2(c, f, d); }
int cuCtxGetCurrent(void **c) { *c = current_ctx; return 0; }
int cuCtxSetCurrent(void *c) { current_ctx = c; return 0; }
int cuCtxSynchronize(void) { return 0; }
int cuCtxDestroy_v2(void *c) { return 0; }
int cuGetErrorString(int e, const char **s) { *s = "stub"; return 0; }
int cuGetErrorName(int e, const char **s) { *s = "stub"; return 0; }

int cuMemAlloc_v2(u64 *p, size_t n) {
    void *m = aligned_alloc(256, (n + 255) & ~(size_t)255);
    if (!m) return 2;
    memset(m, 0, n);
    *p = (u64)(uintptr_t)m;
    return 0;
}
int cuMemFree_v2(u64 p) { free((void *)(uintptr_t)p); return 0; }
int cuMemcpyHtoD_v2(u64 d, const void *s, size_t n) { memcpy((void *)(uintptr_t)d, s, n); return 0; }
int cuMemcpyHtoD(u64 d, const void *s, size_t n) { return cuMemcpyHtoD_v2(d, s, n); }
int cuMemcpyHtoDAsync_v2(u64 d, const void *s, size_t n, void *st) { return cuMemcpyHtoD_v2(d, s, n); }
int cuMemcpyHtoDAsync(u64 d, const void *s, size_t n, void *st) { return cuMemcpyHtoD_v2(d, s, n); }
int cuMemcpyDtoH_v2(void *d, u64 s, size_t n) { memcpy(d, (void *)(uintptr_t)s, n); return 0; }
int cuMemcpyDtoH(void *d, u64 s, size_t n) { return cuMemcpyDtoH_v2(d, s, n); }
int cuMemcpyDtoHAsync_v2(void *d, u64 s, size_t n, void *st) { return cuMemcpyDtoH_v2(d, s, n); }
int cuMemcpyDtoHAsync(void *d, u64 s, size_t n, void *st) { return cuMemcpyDtoH_v2(d, s, n); }
int cuMemcpyDtoD_v2(u64 d, u64 s, size_t n) { memmove((void *)(uintptr_t)d, (void *)(uintptr_t)s, n); return 0; }
int cuMemcpyDtoD(u64 d, u64 s, size_t n) { return cuMemcpyDtoD_v2(d, s, n); }
int cuMemcpyDtoDAsync_v2(u64 d, u64 s, size_t n, void *st) { return cuMemcpyDtoD_v2(d, s, n); }
int cuMemcpyDtoDAsync(u64 d, u64 s, size_t n, void *st) { return cuMemcpyDtoD_v2(d, s, n); }
int cuMemsetD8_v2(u64 p, unsigned char v, size_t n) { memset((void *)(uintptr_t)p, v, n); return 0; }
int cuMemsetD8(u64 p, unsigned char v, size_t n) { return cuMemsetD8_v2(p, v, n); }
int cuMemsetD32Async(u64 p, unsigned v, size_t n, void *st) {
    unsigned *q = (unsigned *)(uintptr_t)p;
    for (size_t i = 0; i < n; i++) q[i] = v;
    return 0;
}

int cuModuleLoadData(void **m, const void *img) { *m = &MOD; return 0; }
int cuModuleGetFunction(void **f, void *m, const char *n) { *f = &FN; return 0; }
int cuModuleUnload(void *m) { return 0; }
int cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                   unsigned bz, unsigned sh, void *st, void **args, void **extra) { return 0; }

int cuStreamCreate(void **s, unsigned f) { *s = &STREAM; return 0; }
int cuStreamDestroy_v2(void *s) { return 0; }
int cuStreamSynchronize(void *s) { return 0; }
int cuStreamQuery(void *s) { return 0; }
int cuStreamWaitEvent(void *s, void *e, unsigned f) { return 0; }
int cuEventCreate(void **e, unsigned f) { *e = malloc(8); return 0; }
int cuEventDestroy_v2(void *e) { free(e); return 0; }
int cuEventRecord(void *e, void *s) { return 0; }
int cuEventSynchronize(void *e) { return 0; }
int cuEventQuery(void *e) { return 0; }
int cuEventElapsedTime(float *ms, void *a, void *b) { *ms = 0; return 0; }
int cuStreamBeginCapture_v2(void *s, int m) { return 0; }
int cuStreamBeginCapture(void *s, int m) { return 0; }
int cuStreamEndCapture(void *s, void **g) { *g = &GRAPH; return 0; }
int cuStreamEndCapture_v2(void *s, void **g) { *g = &GRAPH; return 0; }
int cuGraphInstantiateWithFlags(void **x, void *g, u64 f) { *x = &GEXEC; return 0; }
int cuGraphInstantiate(void **x, void *g, void *a, void *b, size_t c) { *x = &GEXEC; return 0; }
int cuGraphLaunch(void *x, void *s) { return 0; }
int cuGraphDestroy(void *g) { return 0; }
int cuGraphExecDestroy(void *x) { return 0; }

int cublasCreate_v2(void **h) { *h = &HANDLE; return 0; }
int cublasCreate(void **h) { *h = &HANDLE; return 0; }
int cublasDestroy_v2(void *h) { return 0; }
int cublasSetStream_v2(void *h, void *s) { return 0; }
int cublasSetStream(void *h, void *s) { return 0; }
int cublasSetMathMode(void *h, int m) { return 0; }
int cublasSgemm_v2(void) { return 0; }
int cublasSgemm(void) { return 0; }
int cublasGemmEx(void) { return 0; }
int cublasSgemmStridedBatched(void) { return 0; }
int cublasHgemm(void) { return 0; }

int nvrtcCreateProgram(void **p, const char *src, const char *name, int n, const char **h, const char **i) { *p = &PROG; return 0; }
int nvrtcCompileProgram(void *p, int n, const char **o) { return 0; }
int nvrtcGetPTXSize(void *p, size_t *s) { *s = 16; return 0; }
int nvrtcGetPTX(void *p, char *b) { strcpy(b, "// stub ptx    "); return 0; }
int nvrtcGetProgramLogSize(void *p, size_t *s) { *s = 1; return 0; }
int nvrtcGetProgramLog(void *p, char *l) { l[0] = 0; return 0; }
int nvrtcDestroyProgram(void **p) { return 0; }
const char *nvrtcGetErrorString(int e) { return "stub"; }
