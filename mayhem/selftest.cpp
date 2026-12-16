// Functional known-answer tests for the rmm code the harnesses fuzz, runnable without a GPU.
//
// rmm's own GoogleTest suite (cpp/tests) needs a CUDA device for every test binary, so it cannot
// run on the fuzzing / grading hosts. These checks exercise the same host-runnable paths
// (pool, binning, fixed_size, limiting/tracking/statistics/aligned/logging adaptors and the log
// CSV parser) and assert concrete values. Output: one "PASS <name>" / "FAIL <name>" line per test
// and a final "SUMMARY <passed> <failed>" line, parsed by mayhem/test.sh.
#include "harnesses/host_upstream.hpp"

#include "harnesses/log_reader.hpp"

#include <rmm/error.hpp>
#include <rmm/mr/aligned_resource_adaptor.hpp>
#include <rmm/mr/binning_memory_resource.hpp>
#include <rmm/mr/fixed_size_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/logging_resource_adaptor.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/system_memory_resource.hpp>
#include <rmm/mr/tracking_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int passed = 0;
int failed = 0;
auto const S = cuda::stream_ref{cudaStream_t{nullptr}};

void run(char const* name, std::function<bool()> const& fn)
{
  bool ok = false;
  try {
    ok = fn();
  } catch (std::exception const& e) {
    std::cout << "  exception: " << e.what() << "\n";
    ok = false;
  }
  std::cout << (ok ? "PASS " : "FAIL ") << name << std::endl;
  (ok ? passed : failed)++;
}

std::string write_tmp(std::string const& content)
{
  char const* dir = std::getenv("TMPDIR");
  std::string path = std::string{dir != nullptr && *dir ? dir : "/tmp"} + "/rmm_selftest_XXXXXX.csv";
  int fd = mkstemps(path.data(), 4);
  if (fd < 0) { std::abort(); }
  close(fd);
  std::ofstream{path} << content;
  return path;
}

bool aligned256(void* p) { return reinterpret_cast<std::uintptr_t>(p) % 256 == 0; }

}  // namespace

int main()
{
  run("parse_csv_known_log", [] {
    auto path = write_tmp(
      "Thread,Time,Action,Pointer,Size,Stream\n"
      "1656,04:05:16.733205,allocate,0x532400,100,0\n"
      "1657,04:05:16.733300,free,0x532400,100,7\n"
      "1656,04:05:16.733400,allocate failure,(nil),4096,0\n");
    auto ev = fuzz::read_rmm_log(path);
    std::remove(path.c_str());
    return ev.size() == 3 && ev[0].act == fuzz::log_action::allocate && ev[0].thread_id == 1656 &&
           ev[0].pointer == 0x532400 && ev[0].size == 100 &&
           ev[1].act == fuzz::log_action::free && ev[1].thread_id == 1657 && ev[1].stream == 7 &&
           ev[1].index == 1 && ev[2].act == fuzz::log_action::allocate_failure &&
           ev[2].pointer == 0 && ev[2].size == 4096;
  });

  run("parse_csv_rejects_bad_action", [] {
    auto path = write_tmp("Thread,Time,Action,Pointer,Size,Stream\n1,00:00:00.0,grab,0x10,8,0\n");
    bool threw = false;
    try {
      (void)fuzz::read_rmm_log(path);
    } catch (rmm::logic_error const&) {
      threw = true;
    }
    std::remove(path.c_str());
    return threw;
  });

  run("pool_allocations_aligned_disjoint", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    rmm::mr::pool_memory_resource pool{up, std::size_t{1} << 20, std::size_t{8} << 20};
    void* a = pool.allocate(S, 1000, 256);
    void* b = pool.allocate(S, 3000, 256);
    auto const pa = reinterpret_cast<std::uintptr_t>(a);
    auto const pb = reinterpret_cast<std::uintptr_t>(b);
    bool const ok = aligned256(a) && aligned256(b) && (pa + 1024 <= pb || pb + 3072 <= pa) &&
                    pool.pool_size() == (std::size_t{1} << 20);
    pool.deallocate(S, a, 1000, 256);
    pool.deallocate(S, b, 3000, 256);
    return ok;
  });

  run("pool_reuses_freed_block", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    rmm::mr::pool_memory_resource pool{up, std::size_t{1} << 20};
    void* a = pool.allocate(S, 4096, 256);
    pool.deallocate(S, a, 4096, 256);
    void* b = pool.allocate(S, 4096, 256);
    pool.deallocate(S, b, 4096, 256);
    return a == b;
  });

  run("pool_grows_then_hits_maximum", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    rmm::mr::pool_memory_resource pool{up, std::size_t{1} << 20, std::size_t{4} << 20};
    void* a = pool.allocate(S, std::size_t{3} << 20, 256);
    bool const grew = pool.pool_size() > (std::size_t{1} << 20) &&
                      pool.pool_size() <= (std::size_t{4} << 20);
    bool threw = false;
    try {
      (void)pool.allocate(S, std::size_t{2} << 20, 256);
    } catch (rmm::out_of_memory const&) {
      threw = true;
    }
    pool.deallocate(S, a, std::size_t{3} << 20, 256);
    return grew && threw;
  });

  run("pool_returns_memory_to_upstream", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    {
      rmm::mr::pool_memory_resource pool{up, std::size_t{1} << 20};
      void* a = pool.allocate(S, 512, 256);
      pool.deallocate(S, a, 512, 256);
      if (up.used() != (std::size_t{1} << 20)) { return false; }
    }
    return up.used() == 0;
  });

  run("fixed_size_block_size_and_carving", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    rmm::mr::fixed_size_memory_resource fixed{up, 1000, 4};
    void* a = fixed.allocate(S, 10, 256);
    void* b = fixed.allocate(S, 10, 256);
    auto const d = reinterpret_cast<std::intptr_t>(b) - reinterpret_cast<std::intptr_t>(a);
    bool const ok = fixed.get_block_size() == 1024 && (d == 1024 || d == -1024) &&
                    up.used() == 4 * 1024;
    fixed.deallocate(S, a, 10, 256);
    fixed.deallocate(S, b, 10, 256);
    return ok;
  });

  run("binning_routes_small_and_large", [] {
    fuzz::host_upstream_resource up{std::size_t{256} << 20};
    rmm::mr::binning_memory_resource bin{up, 10, 12};  // bins of 1 KiB, 2 KiB, 4 KiB
    void* small = bin.allocate(S, 1500, 256);
    std::size_t const after_small = up.used();
    void* big = bin.allocate(S, 100000, 256);  // larger than every bin: straight to upstream
    bool const ok = aligned256(small) && after_small > 0 && up.used() == after_small + 100000;
    bin.deallocate(S, big, 100000, 256);
    bin.deallocate(S, small, 1500, 256);
    return ok && up.used() == after_small;
  });

  run("limiting_accounts_and_limits", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    rmm::mr::limiting_resource_adaptor lim{up, 4096};
    void* a = lim.allocate(S, 1000, 256);
    bool const counted = lim.get_allocated_bytes() == 1024 && lim.get_allocation_limit() == 4096;
    bool threw = false;
    try {
      (void)lim.allocate(S, 4000, 256);
    } catch (rmm::out_of_memory const&) {
      threw = true;
    }
    lim.deallocate(S, a, 1000, 256);
    return counted && threw && lim.get_allocated_bytes() == 0;
  });

  run("tracking_and_statistics_counters", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    rmm::mr::statistics_resource_adaptor stats{up};
    rmm::mr::tracking_resource_adaptor track{stats};
    void* a = track.allocate(S, 100, 256);
    void* b = track.allocate(S, 300, 256);
    bool const mid = track.get_outstanding_allocations().size() == 2 &&
                     track.get_allocated_bytes() == 400 &&
                     stats.get_allocations_counter().value == 2 &&
                     stats.get_bytes_counter().value == 400;
    track.deallocate(S, a, 100, 256);
    bool const end = track.get_outstanding_allocations().size() == 1 &&
                     stats.get_bytes_counter().value == 300 && stats.get_bytes_counter().peak == 400 &&
                     stats.get_allocations_counter().total == 2;
    track.deallocate(S, b, 300, 256);
    return mid && end;
  });

  run("aligned_adaptor_alignment", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    rmm::mr::aligned_resource_adaptor al{up, 4096, 65536};
    void* big = al.allocate(S, 100000, 256);
    bool const ok = reinterpret_cast<std::uintptr_t>(big) % 4096 == 0;
    al.deallocate(S, big, 100000, 256);
    return ok && up.used() == 0;
  });

  run("logging_adaptor_round_trip", [] {
    fuzz::host_upstream_resource up{std::size_t{64} << 20};
    std::ostringstream out;
    {
      rmm::mr::logging_resource_adaptor logmr{up, out, true};
      void* a = logmr.allocate(S, 1234, 256);
      logmr.deallocate(S, a, 1234, 256);
      logmr.flush();
    }
    auto path = write_tmp(out.str());
    auto ev = fuzz::read_rmm_log(path);
    std::remove(path.c_str());
    return ev.size() == 2 && ev[0].act == fuzz::log_action::allocate && ev[0].size == 1234 &&
           ev[1].act == fuzz::log_action::free && ev[1].size == 1234 &&
           ev[0].pointer == ev[1].pointer && ev[0].pointer != 0;
  });

  run("system_resource_aligned_and_rejects_big_alignment", [] {
    rmm::mr::system_memory_resource sys;
    void* p = sys.allocate(S, 1000, 256);
    bool const ok = p != nullptr && aligned256(p) && sys.allocate(S, 0, 256) == nullptr;
    std::memset(p, 0xab, 1000);
    sys.deallocate(S, p, 1000, 256);
    bool threw = false;
    try {
      (void)sys.allocate(S, 64, 4096);
    } catch (rmm::bad_alloc const&) {
      threw = true;
    }
    return ok && threw;
  });

  std::cout << "SUMMARY " << passed << " " << failed << std::endl;
  return failed == 0 ? 0 : 1;
}
