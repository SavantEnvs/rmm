// Fuzz rmm::mr::pool_memory_resource through its public stream-ordered API.
//
// Input: pool parameters (initial size, optional maximum size), then a sequence of operations
// (allocate N bytes on stream S / free block K on stream S / query pool size). Reaches
// pool_memory_resource_impl (growth, max-size limit, block splitting), coalescing_free_list (merge
// on free) and stream_ordered_memory_resource (per-stream free lists, events, stealing blocks from
// other streams). Upstream is a malloc-backed resource so ASan sees real slab bounds; every block
// is tag-filled and re-checked on free to catch overlapping blocks.
#include "host_upstream.hpp"

#include <rmm/error.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <fuzzer/FuzzedDataProvider.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace {
// Streams: the default stream, the legacy and per-thread default streams, and two opaque stream
// handles (the host CUDA stub treats every handle as a valid, already-idle stream).
cudaStream_t pick_stream(FuzzedDataProvider& fdp)
{
  static constexpr std::uintptr_t handles[] = {0x0, 0x1, 0x2, 0x7000, 0x7010};
  return reinterpret_cast<cudaStream_t>(handles[fdp.ConsumeIntegralInRange<std::size_t>(0, 4)]);
}
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
  FuzzedDataProvider fdp(data, size);
  constexpr std::size_t capacity = std::size_t{64} << 20;  // host memory the upstream may hand out
  fuzz::host_upstream_resource upstream{capacity};

  std::size_t const initial = fdp.ConsumeIntegralInRange<std::size_t>(0, 1 << 16) * 256;
  std::optional<std::size_t> maximum;
  if (fdp.ConsumeBool()) {
    maximum = fdp.ConsumeIntegralInRange<std::size_t>(0, std::size_t{1} << 26);
  }

  std::vector<fuzz::block> live;
  unsigned char tag = 1;
  try {
    rmm::mr::pool_memory_resource pool{upstream, initial, maximum};
    while (fdp.remaining_bytes() > 0 && live.size() < 1024) {
      auto const stream = cuda::stream_ref{pick_stream(fdp)};
      switch (fdp.ConsumeIntegralInRange<int>(0, 4)) {
        case 0:
        case 1: {
          std::size_t bytes = fdp.ConsumeIntegralInRange<std::size_t>(0, 1 << 20);
          if (fdp.ConsumeBool() && fdp.ConsumeBool()) { bytes = fdp.ConsumeIntegral<std::size_t>(); }
          try {
            void* ptr = pool.allocate(stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
            fuzz::block b{ptr, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT, tag++};
            if (tag == 0) { tag = 1; }
            fuzz::fill_block(b);
            live.push_back(b);
          } catch (rmm::out_of_memory const&) {
          } catch (rmm::bad_alloc const&) {
          }
          break;
        }
        case 2:
        case 3: {
          if (live.empty()) { break; }
          std::size_t const idx = fdp.ConsumeIntegralInRange<std::size_t>(0, live.size() - 1);
          fuzz::block const b = live[idx];
          fuzz::verify_block(b);
          live[idx] = live.back();
          live.pop_back();
          pool.deallocate(stream, b.ptr, b.size, b.alignment);
          break;
        }
        default: {
          // The pool can never be smaller than what is live in it.
          std::size_t used = 0;
          for (auto const& b : live) { used += b.size; }
          if (pool.pool_size() < used) { fuzz::check_fail(); }
          break;
        }
      }
    }
    for (auto const& b : live) {
      fuzz::verify_block(b);
      pool.deallocate(cuda::stream_ref{cudaStream_t{nullptr}}, b.ptr, b.size, b.alignment);
    }
    live.clear();
  } catch (rmm::logic_error const&) {
    // Invalid pool parameters (e.g. initial > maximum) are rejected by the constructor.
  } catch (rmm::out_of_memory const&) {
  } catch (rmm::bad_alloc const&) {
  }
  // All pool memory goes back to the upstream when the pool is destroyed.
  if (live.empty() && upstream.used() != 0) { fuzz::check_fail(); }
  return 0;
}
