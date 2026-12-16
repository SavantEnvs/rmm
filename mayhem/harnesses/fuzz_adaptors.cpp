// Fuzz rmm's resource adaptors through the public stream-ordered API.
//
// Input: a stack of up to 5 adaptors over a malloc-backed upstream or system_memory_resource — limiting (limit), tracking,
// statistics, aligned (alignment, threshold), logging (to a string stream), thread_safe — then a
// sequence of allocate / free operations with fuzzed sizes and alignments. Reaches
// cpp/src/mr/detail/*_adaptor_impl.cpp: byte accounting and limits, the tracking map, statistics
// counters, aligned_resource_adaptor's pointer bookkeeping, and the logging CSV writer. Checks the
// adaptors' own invariants (tracked/limited bytes, statistics counters) and tag-fills blocks.
#include "host_upstream.hpp"

#include <rmm/error.hpp>
#include <rmm/mr/aligned_resource_adaptor.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/logging_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/system_memory_resource.hpp>
#include <rmm/mr/thread_safe_resource_adaptor.hpp>
#include <rmm/mr/tracking_resource_adaptor.hpp>

#include <fuzzer/FuzzedDataProvider.h>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
  FuzzedDataProvider fdp(data, size);
  fuzz::host_upstream_resource upstream{std::size_t{128} << 20};

  std::optional<rmm::mr::limiting_resource_adaptor> limiting;
  std::optional<rmm::mr::tracking_resource_adaptor> tracking;
  std::optional<rmm::mr::statistics_resource_adaptor> statistics;
  std::ostringstream log;
  std::vector<fuzz::block> live;
  try {
    // Base resource: the malloc-backed upstream, or rmm's own system_memory_resource (operator new
    // through rmm::detail::aligned_host_allocate / aligned_host_deallocate).
    cuda::mr::any_device_resource top{upstream};
    if (fdp.ConsumeBool()) { top = cuda::mr::any_device_resource{rmm::mr::system_memory_resource{}}; }
    int const layers = fdp.ConsumeIntegralInRange<int>(0, 5);
    for (int i = 0; i < layers; ++i) {
      switch (fdp.ConsumeIntegralInRange<int>(0, 5)) {
        case 0:
          if (!limiting) {
            limiting.emplace(top, fdp.ConsumeIntegralInRange<std::size_t>(0, std::size_t{64} << 20));
            top = cuda::mr::any_device_resource{*limiting};
          }
          break;
        case 1:
          if (!tracking) {
            tracking.emplace(top, false);
            top = cuda::mr::any_device_resource{*tracking};
          }
          break;
        case 2:
          if (!statistics) {
            statistics.emplace(top);
            top = cuda::mr::any_device_resource{*statistics};
          }
          break;
        case 3: {
          std::size_t const alignment = std::size_t{1} << fdp.ConsumeIntegralInRange<int>(0, 16);
          std::size_t const threshold = fdp.ConsumeIntegralInRange<std::size_t>(0, 1 << 20);
          top = cuda::mr::any_device_resource{rmm::mr::aligned_resource_adaptor{top, alignment, threshold}};
          break;
        }
        case 4:
          top = cuda::mr::any_device_resource{rmm::mr::logging_resource_adaptor{top, log, false}};
          break;
        default:
          top = cuda::mr::any_device_resource{rmm::mr::thread_safe_resource_adaptor{top}};
          break;
      }
    }

    unsigned char tag = 1;
    while (fdp.remaining_bytes() > 0 && live.size() < 512) {
      auto const stream = cuda::stream_ref{cudaStream_t{nullptr}};
      if (fdp.ConsumeIntegralInRange<int>(0, 2) != 0) {
        // 0-byte requests return nullptr, which the tracking map cannot key; keep requests >= 1.
        std::size_t const bytes     = fdp.ConsumeIntegralInRange<std::size_t>(1, 1 << 20);
        std::size_t const alignment = std::size_t{1} << fdp.ConsumeIntegralInRange<int>(0, 12);
        try {
          void* ptr = top.allocate(stream, bytes, alignment);
          // Every adaptor stack bottoms out in the upstream, which aligns to at least max_align_t.
          fuzz::block b{ptr, bytes, alignof(std::max_align_t), tag++};
          if (tag == 0) { tag = 1; }
          fuzz::fill_block(b);
          b.alignment = alignment;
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
        top.deallocate(stream, b.ptr, b.size, b.alignment);
      }
      // Accounting invariants.
      if (tracking && tracking->get_outstanding_allocations().size() != live.size()) {
        fuzz::check_fail();
      }
      if (statistics && statistics->get_allocations_counter().value !=
                          static_cast<int64_t>(live.size())) {
        fuzz::check_fail();
      }
      if (limiting && limiting->get_allocated_bytes() > limiting->get_allocation_limit()) {
        fuzz::check_fail();
      }
    }
    for (auto const& b : live) {
      fuzz::verify_block(b);
      top.deallocate(cuda::stream_ref{cudaStream_t{nullptr}}, b.ptr, b.size, b.alignment);
    }
    live.clear();
    if (tracking && tracking->get_allocated_bytes() != 0) { fuzz::check_fail(); }
    if (limiting && limiting->get_allocated_bytes() != 0) { fuzz::check_fail(); }
    if (statistics && statistics->get_bytes_counter().value != 0) { fuzz::check_fail(); }
  } catch (rmm::logic_error const&) {
  } catch (rmm::out_of_memory const&) {
  } catch (rmm::bad_alloc const&) {
  }
  return 0;
}
