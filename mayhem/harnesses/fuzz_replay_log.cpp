// Fuzz the RMM allocation-log reader and replay, as upstream's REPLAY_BENCH does
// (cpp/benchmarks/replay/replay.cpp).
//
// Input: an RMM log CSV — the format logging_resource_adaptor writes:
//   Thread,Time,Action,Pointer,Size,Stream
//   1656,04:05:16.733205,allocate,0x532400,100,0
// rmm::detail::parse_csv (cpp/benchmarks/utilities/log_parser.hpp, on the vendored rapidcsv) only
// reads from a file, so the input is written to a scratch file under $TMPDIR. The parsed events
// are then replayed in order like replay.cpp does — allocate -> mr.allocate(size), free ->
// mr.deallocate of the matching earlier allocation — on a pool_memory_resource or a
// binning_memory_resource over a malloc-backed upstream (replay.cpp's resource choices), using
// the stream-ordered API (the *_sync calls replay.cpp uses need a GPU).
#include "host_upstream.hpp"

#include "log_reader.hpp"

#include <rmm/error.hpp>
#include <rmm/mr/binning_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

std::string scratch_path()
{
  char const* dir = std::getenv("TMPDIR");
  std::string path = std::string{(dir != nullptr && *dir != '\0') ? dir : "/tmp"} +
                     "/rmm_replay_XXXXXX.csv";
  int fd = mkstemps(path.data(), 4);
  if (fd < 0) { std::abort(); }
  close(fd);
  return path;
}

template <typename MR>
void replay(std::vector<fuzz::log_event> const& events, MR& mr)
{
  struct allocation {
    fuzz::block b;
    std::size_t bytes;
  };
  std::unordered_map<uintptr_t, allocation> live;  // log pointer -> our allocation
  auto const stream = cuda::stream_ref{cudaStream_t{nullptr}};
  unsigned char tag = 1;
  for (auto const& e : events) {
    if (e.act == fuzz::log_action::allocate) {
      if (live.count(e.pointer) != 0) { continue; }  // pointer reused without a free in the log
      try {
        void* ptr = mr.allocate(stream, e.size, rmm::CUDA_ALLOCATION_ALIGNMENT);
        // Tag-fill the head of the block (bounded so huge logged sizes stay fast).
        fuzz::block b{ptr, std::min<std::size_t>(e.size, 1 << 16), rmm::CUDA_ALLOCATION_ALIGNMENT,
                      tag++};
        if (tag == 0) { tag = 1; }
        fuzz::fill_block(b);
        live.emplace(e.pointer, allocation{b, e.size});
      } catch (rmm::out_of_memory const&) {
      } catch (rmm::bad_alloc const&) {
      }
    } else if (e.act == fuzz::log_action::free) {
      auto it = live.find(e.pointer);
      if (it == live.end()) { continue; }  // free of a pointer the log never allocated
      fuzz::verify_block(it->second.b);
      mr.deallocate(stream, it->second.b.ptr, it->second.bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      live.erase(it);
    }
  }
  for (auto& [key, a] : live) {
    fuzz::verify_block(a.b);
    mr.deallocate(stream, a.b.ptr, a.bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
  if (size == 0) { return 0; }
  bool const use_binning = (data[0] & 1) != 0;  // first byte picks the replay resource
  static std::string const path = scratch_path();
  FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) { std::abort(); }
  std::fwrite(data + 1, 1, size - 1, f);
  std::fclose(f);

  std::vector<fuzz::log_event> events;
  try {
    events = fuzz::read_rmm_log(path);
  } catch (std::exception const&) {
    // Malformed logs are rejected with rapidcsv / std::sto* / rmm::logic_error exceptions.
    return 0;
  }

  fuzz::host_upstream_resource upstream{std::size_t{256} << 20};
  try {
    if (use_binning) {
      rmm::mr::binning_memory_resource mr{upstream, 8, 22};
      replay(events, mr);
    } else {
      rmm::mr::pool_memory_resource mr{upstream, std::size_t{1} << 20, std::size_t{128} << 20};
      replay(events, mr);
    }
  } catch (rmm::out_of_memory const&) {
  } catch (rmm::bad_alloc const&) {
  }
  return 0;
}
