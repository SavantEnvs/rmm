// Thin bridge to rmm::detail::parse_csv (cpp/benchmarks/utilities/log_parser.hpp).
//
// log_parser.hpp declares `namespace rmm::detail` outside rmm's inline ABI namespace
// (rmm::_RMM_<major>_<minor>), so in a TU that also includes rmm's resource headers every
// `rmm::detail::` reference becomes ambiguous. log_reader.cpp includes only log_parser.hpp and
// copies its events into this plain struct.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fuzz {

enum class log_action { allocate, free, allocate_failure };

struct log_event {
  log_action act;
  std::size_t size;
  std::uintptr_t pointer;
  std::size_t thread_id;
  std::uintptr_t stream;
  std::size_t index;
};

// Calls rmm::detail::parse_csv(path); throws what it throws.
std::vector<log_event> read_rmm_log(std::string const& path);

}  // namespace fuzz
