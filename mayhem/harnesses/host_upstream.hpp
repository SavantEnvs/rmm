// Shared helpers for the rmm harnesses.
//
// host_upstream_resource: a malloc-backed device-memory-resource stand-in (there is no GPU on the
// fuzzing hosts). Each upstream block is a real heap allocation, so ASan sees the bounds of the
// slabs that pool / binning / fixed_size carve up. It satisfies cuda::mr::resource_with<
// device_accessible>, like rmm's own benchmarks/utilities/simulated_memory_resource.hpp.
//
// block_tracker: every block an rmm resource hands out is filled with a per-allocation tag and
// re-checked when it is freed; two live blocks that overlap (a free-list / coalescing bug) corrupt
// each other's tag and trap. Alignment and nullptr results are checked too.
#pragma once

#include <rmm/aligned.hpp>
#include <rmm/detail/error.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace fuzz {

class host_upstream_resource final {
 public:
  explicit host_upstream_resource(std::size_t capacity)
    : state_{std::make_shared<state>(capacity)}
  {
  }

  void* allocate(cuda::stream_ref, std::size_t bytes, std::size_t alignment)
  {
    RMM_EXPECTS(rmm::is_supported_alignment(alignment), "bad alignment", rmm::logic_error);
    if (bytes > state_->capacity - state_->used) { throw rmm::out_of_memory("host upstream full"); }
    std::size_t const align = alignment < alignof(std::max_align_t) ? alignof(std::max_align_t)
                                                                    : alignment;
    void* ptr = std::aligned_alloc(align, rmm::align_up(bytes == 0 ? 1 : bytes, align));
    if (ptr == nullptr) { throw rmm::bad_alloc("aligned_alloc failed"); }
    state_->used += bytes;
    return ptr;
  }
  void deallocate(cuda::stream_ref, void* ptr, std::size_t bytes, std::size_t) noexcept
  {
    state_->used -= bytes;
    std::free(ptr);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    return allocate(cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
  }
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    deallocate(cuda::stream_ref{cudaStream_t{nullptr}}, ptr, bytes, alignment);
  }
  bool operator==(host_upstream_resource const& other) const noexcept
  {
    return state_ == other.state_;
  }
  bool operator!=(host_upstream_resource const& other) const noexcept { return !(*this == other); }
  friend void get_property(host_upstream_resource const&, cuda::mr::device_accessible) noexcept {}

  [[nodiscard]] std::size_t used() const noexcept { return state_->used; }

 private:
  struct state {
    explicit state(std::size_t cap) : capacity{cap} {}
    std::size_t capacity;
    std::size_t used{0};
  };
  std::shared_ptr<state> state_;
};

static_assert(cuda::mr::resource_with<host_upstream_resource, cuda::mr::device_accessible>);

struct block {
  void* ptr;
  std::size_t size;
  std::size_t alignment;
  unsigned char tag;
};

inline void check_fail() { __builtin_trap(); }

inline void fill_block(block const& b)
{
  if (b.ptr == nullptr) {
    if (b.size != 0) { check_fail(); }  // rmm returns nullptr only for 0-byte requests
    return;
  }
  if (reinterpret_cast<std::uintptr_t>(b.ptr) % b.alignment != 0) { check_fail(); }
  std::memset(b.ptr, b.tag, b.size);
}

inline void verify_block(block const& b)
{
  auto const* p = static_cast<unsigned char const*>(b.ptr);
  for (std::size_t i = 0; i < b.size; ++i) {
    if (p[i] != b.tag) { check_fail(); }
  }
}

}  // namespace fuzz
