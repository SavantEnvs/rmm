// Host-only stand-in for the CUDA runtime (libcudart) — an environment mock, not a patch of rmm.
//
// The fuzzing hosts have no GPU and no CUDA driver, so the real libcudart fails every call with
// cudaErrorInsufficientDriver and rmm's RMM_ASSERT_CUDA_SUCCESS asserts abort on the first
// cudaEventCreate. This file models "one device with no allocatable device memory":
//   * stream / event bookkeeping succeeds (events and non-default streams are opaque host tokens;
//     synchronization is a no-op and host callbacks run at once, because nothing ever runs
//     asynchronously; graph capture is cudaErrorNotSupported),
//   * every device/managed/pinned allocation, memcpy, memory-pool and memory-info call reports
//     cudaErrorNoDevice, so the rmm resources that wrap them throw rmm::cuda_error/bad_alloc.
//   * cudaPointerGetAttributes reports every pointer as unregistered (pageable) host memory,
//   * cudaDevAttrPageableMemoryAccess is 1, so rmm::mr::system_memory_resource (operator new +
//     rmm's aligned host allocation) works.
// The fuzzed rmm code (pool / binning / fixed_size / adaptors / stream_ordered_memory_resource)
// gets its memory from the harness's malloc-backed upstream or from system_memory_resource.
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {
std::atomic<std::uintptr_t> next_token{0x1000};
void* make_token() { return reinterpret_cast<void*>(next_token.fetch_add(0x10)); }
}  // namespace

extern "C" {

const char* cudaGetErrorName(cudaError_t error)
{
  switch (error) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
    case cudaErrorNoDevice: return "cudaErrorNoDevice";
    default: return "cudaErrorUnknown";
  }
}
const char* cudaGetErrorString(cudaError_t error)
{
  switch (error) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorNoDevice: return "no CUDA-capable device is detected (host-only stub)";
    default: return "unknown error";
  }
}
cudaError_t cudaGetLastError(void) { return cudaSuccess; }

cudaError_t cudaDriverGetVersion(int* v)
{
  if (v == nullptr) return cudaErrorInvalidValue;
  *v = CUDART_VERSION;
  return cudaSuccess;
}
cudaError_t cudaRuntimeGetVersion(int* v)
{
  if (v == nullptr) return cudaErrorInvalidValue;
  *v = CUDART_VERSION;
  return cudaSuccess;
}
cudaError_t cudaGetDevice(int* device)
{
  if (device == nullptr) return cudaErrorInvalidValue;
  *device = 0;
  return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) { return device == 0 ? cudaSuccess : cudaErrorInvalidDevice; }
cudaError_t cudaGetDeviceCount(int* count)
{
  if (count == nullptr) return cudaErrorInvalidValue;
  *count = 1;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device)
{
  if (value == nullptr) return cudaErrorInvalidValue;
  if (device != 0) return cudaErrorInvalidDevice;
  // The modelled device can address pageable host memory (system-allocated memory, as on
  // HMM/ATS systems), which is what rmm::mr::system_memory_resource requires; it has no other
  // optional features (no memory pools, ...).
  *value = (attr == cudaDevAttrPageableMemoryAccess) ? 1 : 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceSynchronize(void) { return cudaSuccess; }

// Streams and events: host tokens; all work is synchronous, so waits are no-ops.
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags)
{
  if (stream == nullptr) return cudaErrorInvalidValue;
  // Tokens are 16-byte aligned; the low bit remembers cudaStreamNonBlocking for cudaStreamGetFlags.
  auto token = reinterpret_cast<std::uintptr_t>(make_token()) | (flags & cudaStreamNonBlocking);
  *stream    = reinterpret_cast<cudaStream_t>(token);
  return cudaSuccess;
}
cudaError_t cudaStreamCreate(cudaStream_t* stream) { return cudaStreamCreateWithFlags(stream, 0); }
cudaError_t cudaStreamGetFlags(cudaStream_t stream, unsigned int* flags)
{
  if (flags == nullptr) return cudaErrorInvalidValue;
  auto token = reinterpret_cast<std::uintptr_t>(stream);
  // The default / legacy / per-thread streams (handles below the first token) are blocking.
  *flags = token < 0x1000 ? cudaStreamDefault : static_cast<unsigned int>(token & cudaStreamNonBlocking);
  return cudaSuccess;
}
// Work on a stream completes immediately, so a host callback runs at once, in order.
cudaError_t cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t fn, void* user_data)
{
  if (fn == nullptr) return cudaErrorInvalidValue;
  fn(user_data);
  return cudaSuccess;
}
// No graph capture without a device.
cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaErrorNotSupported; }
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph)
{
  if (graph != nullptr) *graph = nullptr;
  return cudaErrorNotSupported;
}
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t*, cudaGraph_t, unsigned long long)
{
  return cudaErrorNotSupported;
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaErrorNotSupported; }
cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaErrorNotSupported; }
cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
cudaError_t cudaStreamGetId(cudaStream_t stream, unsigned long long* id)
{
  if (id == nullptr) return cudaErrorInvalidValue;
  *id = static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(stream));
  return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int)
{
  if (event == nullptr) return cudaErrorInvalidValue;
  *event = static_cast<cudaEvent_t>(make_token());
  return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* event) { return cudaEventCreateWithFlags(event, 0); }
cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }

// No device memory.
cudaError_t cudaMalloc(void** ptr, size_t)
{
  if (ptr != nullptr) *ptr = nullptr;
  return cudaErrorNoDevice;
}
cudaError_t cudaMallocManaged(void** ptr, size_t, unsigned int)
{
  if (ptr != nullptr) *ptr = nullptr;
  return cudaErrorNoDevice;
}
cudaError_t cudaHostAlloc(void** ptr, size_t, unsigned int)
{
  if (ptr != nullptr) *ptr = nullptr;
  return cudaErrorNoDevice;
}
cudaError_t cudaMallocFromPoolAsync(void** ptr, size_t, cudaMemPool_t, cudaStream_t)
{
  if (ptr != nullptr) *ptr = nullptr;
  return cudaErrorNoDevice;
}
cudaError_t cudaFree(void* ptr) { return ptr == nullptr ? cudaSuccess : cudaErrorInvalidValue; }
cudaError_t cudaFreeAsync(void* ptr, cudaStream_t)
{
  return ptr == nullptr ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t cudaFreeHost(void* ptr) { return ptr == nullptr ? cudaSuccess : cudaErrorInvalidValue; }
cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes)
{
  if (free_bytes != nullptr) *free_bytes = 0;
  if (total_bytes != nullptr) *total_bytes = 0;
  return cudaErrorNoDevice;
}
cudaError_t cudaMemPoolCreate(cudaMemPool_t*, const cudaMemPoolProps*) { return cudaErrorNoDevice; }
cudaError_t cudaMemPoolDestroy(cudaMemPool_t) { return cudaErrorNoDevice; }
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t, cudaMemPoolAttr, void*)
{
  return cudaErrorNoDevice;
}
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t)
{
  return cudaErrorNoDevice;
}
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaErrorNoDevice; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaErrorNoDevice; }
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t, cudaMemPoolAttr, void*) { return cudaErrorNoDevice; }
cudaError_t cudaMemRangeGetAttribute(void*, size_t, cudaMemRangeAttribute, const void*, size_t)
{
  return cudaErrorNoDevice;
}
// Every pointer is pageable host memory the runtime does not know about (CUDA >= 11 semantics).
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr)
{
  if (attributes == nullptr) return cudaErrorInvalidValue;
  attributes->type          = cudaMemoryTypeUnregistered;
  attributes->device        = -1;
  attributes->devicePointer = nullptr;
  attributes->hostPointer   = const_cast<void*>(ptr);
  return cudaSuccess;
}
cudaError_t cudaMemAdvise(const void*, size_t, cudaMemoryAdvise, int)
{
  return cudaErrorNoDevice;
}
cudaError_t cudaMemPrefetchAsync(const void*, size_t, int, cudaStream_t)
{
  return cudaErrorNoDevice;
}

}  // extern "C"
