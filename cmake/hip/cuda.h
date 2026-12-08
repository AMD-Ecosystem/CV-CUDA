#pragma once
#include "CvCudaHipCompat.h"

#include <stdint.h>

// The few CUDA driver API names the tests use to inspect a captured graph's
// kernel launch geometry. HIP reports the same data through the runtime as
// hipKernelNodeParams, whose block and grid sizes are dim3 members rather than
// separate scalar fields, so the driver struct is rebuilt from it.
#if defined(__cplusplus)
typedef hipError_t CUresult;
#    define CUDA_SUCCESS hipSuccess

struct CUDA_KERNEL_NODE_PARAMS
{
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
};

inline CUresult cuGraphKernelNodeGetParams(hipGraphNode_t node, CUDA_KERNEL_NODE_PARAMS *params)
{
    hipKernelNodeParams hipParams{};
    hipError_t          err = hipGraphKernelNodeGetParams(node, &hipParams);
    if (err == hipSuccess)
    {
        params->gridDimX       = hipParams.gridDim.x;
        params->gridDimY       = hipParams.gridDim.y;
        params->gridDimZ       = hipParams.gridDim.z;
        params->blockDimX      = hipParams.blockDim.x;
        params->blockDimY      = hipParams.blockDim.y;
        params->blockDimZ      = hipParams.blockDim.z;
        params->sharedMemBytes = hipParams.sharedMemBytes;
    }
    return err;
}

// The driver API names the free-threaded Python bindings use. CUdeviceptr stays an
// integer, as in CUDA, because the bindings convert pointers to it with reinterpret_cast.
typedef uintptr_t CUdeviceptr;
#    define CU_POINTER_ATTRIBUTE_RANGE_START_ADDR HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR

// A failed driver call leaves the runtime's last error alone, while a failed HIP call
// records it (pageable host memory is an expected failure here), so clear what the
// query itself recorded.
inline CUresult cuPointerGetAttribute(void *data, hipPointer_attribute attribute, CUdeviceptr ptr)
{
    hipError_t pending = hipPeekAtLastError();
    hipError_t err     = hipPointerGetAttribute(data, attribute, reinterpret_cast<hipDeviceptr_t>(ptr));
    if (err != hipSuccess && pending == hipSuccess)
    {
        (void)hipGetLastError();
    }
    return err;
}

typedef hipStreamCaptureStatus CUstreamCaptureStatus;
#    define CU_STREAM_CAPTURE_STATUS_NONE hipStreamCaptureStatusNone
#    define cuStreamIsCapturing           hipStreamIsCapturing
#endif
