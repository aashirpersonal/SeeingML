// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// Ordinary CUDA, HIP and SYCL tensors share this policy at 7b923e60.
// ggml-hip/CMakeLists.txt:63-129 builds the CUDA implementation. SYCL uses
// presets.hpp:20, common.hpp:401 and ggml-sycl.cpp:1377-1421. Mixed Vulkan
// uses device-specific alignment and no quantized tail. Custom cards have
// no verified backend even though the catalog supplies a placeholder vendor.
export function usesPaddedBuffers(gpu?: { readonly id: string; readonly vendor: string }) {
  return !!gpu && gpu.id !== 'custom' && ['nvidia', 'amd', 'intel'].includes(gpu.vendor);
}

/** Additional bytes for one independently allocated weight or KV tensor.
 * llama.cpp 7b923e60, ggml/src/ggml-cuda/common.cuh:140, ggml-cuda.cu:1424-1446
 * and ggml-backend.cpp:58-89. Pad the final quantized row ONCE, then align
 * the entire allocation. Views, mapped host tensors and graph scratch differ.
 * quantBytesPerElement includes the scale and is zero for scalar types. */
export function tensorPaddingBytes(bytes: number, width: number, quantBytesPerElement = 0) {
  const tail = ((512 - (width % 512)) % 512) * quantBytesPerElement;
  return Math.ceil((bytes + tail) / 128) * 128 - bytes;
}
