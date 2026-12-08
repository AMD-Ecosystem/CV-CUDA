# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(USE_HIP)
    # rocprofiler-sdk callback tracing takes the place of CUPTI on ROCm. Its headers
    # sit with the HIP headers already on the include path, so only the library is
    # located here.
    find_library(CVCUDA_ROCPROFILER_SDK_LIBRARY
        NAMES rocprofiler-sdk
        HINTS
            ${ROCM_PATH}
            $ENV{ROCM_PATH}
            /opt/rocm
        PATH_SUFFIXES lib lib64
    )
    if(NOT CVCUDA_ROCPROFILER_SDK_LIBRARY)
        message(FATAL_ERROR "Python tests require rocprofiler-sdk from the ROCm installation")
    endif()
elseif(NOT TARGET CUDA::cupti)
    message(FATAL_ERROR
            "Python tests require CUPTI development headers and libraries from the CUDA Toolkit")
endif()

include(${CMAKE_CURRENT_LIST_DIR}/../../../cmake/ConfigDLPack.cmake)

add_library(cvcuda_free_threading_probe MODULE FreeThreadingProbe.cpp)

if(USE_HIP)
    target_link_libraries(cvcuda_free_threading_probe PRIVATE dlpack::dlpack nvcv_types hip::host
                                                                ${CVCUDA_ROCPROFILER_SDK_LIBRARY} ${CMAKE_DL_LIBS} Threads::Threads)
else()
    target_link_libraries(cvcuda_free_threading_probe PRIVATE dlpack::dlpack nvcv_types CUDA::cudart CUDA::cupti
                                                                ${CMAKE_DL_LIBS} Threads::Threads)
endif()

set_target_properties(cvcuda_free_threading_probe PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Install next to the Python tests so packaged test runs use the probe from the
# installed test component rather than retaining a build-tree path.
install(TARGETS cvcuda_free_threading_probe
        LIBRARY DESTINATION "${CMAKE_INSTALL_DATADIR}/python/cvcuda"
        COMPONENT tests)
