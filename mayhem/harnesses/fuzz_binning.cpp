// Fuzz rmm::mr::binning_memory_resource and rmm::mr::fixed_size_memory_resource through their
// public stream-ordered API.
//
// Input: either (a) binning parameters — min/max power-of-two bin exponents and extra add_bin()
// sizes, some backed by a pool — or (b) fixed_size parameters (block size, blocks to preallocate),
// then a sequence of allocate / free operations. Reaches binning_memory_resource_impl (bin
// selection, add_bin), fixed_size_memory_resource_impl + fixed_size_free_list (chunk growth,
// block carving) and stream_ordered_memory_resource. Blocks are tag-filled and re-checked on free.
#include "host_upstream.hpp"

#include <rmm/error.hpp>
#include <rmm/mr/binning_memory_resource.hpp>
#include <rmm/mr/fixed_size_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <fuzzer/FuzzedDataProvider.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace {

cudaStream_t pick_stream(FuzzedDataProvider& fdp)
{
  static constexpr std::uintptr_t handles[] = {0x0, 0x2, 0x7000};
  return reinterpret_cast<cudaStream_t>(handles[fdp.ConsumeIntegralInRange<std::size_t>(0, 2)]);
}

// Drive alloc/free ops against `mr`; sizes never exceed `max_bytes` (fixed_size's contract:
// requests must fit in one block).
template <typename MR>
void run_ops(FuzzedDataProvider& fdp, MR& mr, std::size_t max_bytes)
{
  std::vector<fuzz::block> live;
  unsigned char tag = 1;
  while (fdp.remaining_bytes() > 0 && live.size() < 1024) {
    auto const stream = cuda::stream_ref{pick_stream(fdp)};
    if (fdp.ConsumeIntegralInRange<int>(0, 2) != 0) {
      std::size_t const bytes = fdp.ConsumeIntegralInRange<std::size_t>(0, max_bytes);
      try {
        void* ptr = mr.allocate(stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
        fuzz::block b{ptr, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT, tag++};
        if (tag == 0) { tag = 1; }
        fuzz::fill_block(b);
        live.push_back(b);
      } catch (rmm::out_of_memory const&) {
      } catch (rmm::bad_alloc const&) {
      }
    } else if (!live.empty()) {
      std::size_t const idx = fdp.ConsumeIntegralInRange<std::size_t>(0, live.size() - 1);
      fuzz::block const b = live[idx];
      fuzz::verify_block(b);
      live[idx] = live.back();
      live.pop_back();
      mr.deallocate(stream, b.ptr, b.size, b.alignment);
    }
  }
  for (auto const& b : live) {
    fuzz::verify_block(b);
    mr.deallocate(cuda::stream_ref{cudaStream_t{nullptr}}, b.ptr, b.size, b.alignment);
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
  FuzzedDataProvider fdp(data, size);
  fuzz::host_upstream_resource upstream{std::size_t{256} << 20};
  try {
    if (fdp.ConsumeBool()) {
      // binning_memory_resource: fixed_size bins for [2^min, 2^max], plus extra bins.
      auto const min_exp = fdp.ConsumeIntegralInRange<int8_t>(0, 16);
      auto const max_exp = fdp.ConsumeIntegralInRange<int8_t>(0, 20);
      std::optional<rmm::mr::pool_memory_resource> pool;  // outlives the binning resource
      rmm::mr::binning_memory_resource binning{upstream, min_exp, max_exp};
      int const extra = fdp.ConsumeIntegralInRange<int>(0, 4);
      for (int i = 0; i < extra; ++i) {
        // 0 is reachable (add_bin documents no lower bound); counted down from the max so an
        // exhausted input (FuzzedDataProvider returns the range minimum) gets a normal size, not 0.
        std::size_t const bin_size = (std::size_t{1} << 22) - fdp.ConsumeIntegralInRange<std::size_t>(0, std::size_t{1} << 22);
        if (fdp.ConsumeBool()) {
          if (!pool) { pool.emplace(upstream, std::size_t{1} << 20, std::size_t{64} << 20); }
          binning.add_bin(bin_size, cuda::mr::device_resource_ref{*pool});
        } else {
          binning.add_bin(bin_size);
        }
      }
      run_ops(fdp, binning, std::size_t{1} << 23);
    } else {
      // fixed_size_memory_resource on its own.
      // 0 is reachable (no documented lower bound); counted down so an exhausted input gets 1 MiB.
      std::size_t const block_size = (std::size_t{1} << 20) - fdp.ConsumeIntegralInRange<std::size_t>(0, std::size_t{1} << 20);
      std::size_t const prealloc   = fdp.ConsumeIntegralInRange<std::size_t>(1, 64);
      rmm::mr::fixed_size_memory_resource fixed{upstream, block_size, prealloc};
      run_ops(fdp, fixed, block_size);
    }
  } catch (rmm::out_of_memory const&) {
  } catch (rmm::bad_alloc const&) {
  } catch (rmm::logic_error const&) {
  }
  return 0;
}
