// mg_pdl.cuh - programmatic dependent launch (sm_90+) for the Muse-Glimmer engine's kernels.
//
// A kernel launched with mg_launch may be scheduled while the previous kernel of the stream is still running. It
// must call mg_pdl_wait() before it reads anything an earlier kernel wrote or writes anything an earlier kernel
// reads; before that it may only read the weights. mg_pdl_trigger() lets the next kernel be scheduled once every
// block of this grid has issued it (without it, as this grid's blocks finish). Both are no-ops in a plain launch.
// STRATA_MG_PDL=0 launches everything plainly.
#pragma once

#include <cuda_runtime.h>

#include <cstdlib>

namespace strata::muse_glimmer {

__device__ __forceinline__ void mg_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void mg_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool mg_pdl_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_MG_PDL");
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major >= 9 && !(e != nullptr && e[0] == '0');
    }();
    return on;
}

template <typename... KA, typename... A>
inline void mg_launch(void (*k)(KA...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A... a) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = g;
    cfg.blockDim = b;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = mg_pdl_on() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k, static_cast<KA>(a)...);
}

}  // namespace strata::muse_glimmer
