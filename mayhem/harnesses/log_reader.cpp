#include "log_reader.hpp"

#include <benchmarks/utilities/log_parser.hpp>

namespace fuzz {

std::vector<log_event> read_rmm_log(std::string const& path)
{
  std::vector<log_event> out;
  for (auto const& e : rmm::detail::parse_csv(path)) {
    log_action act = log_action::allocate_failure;
    if (e.act == rmm::detail::action::ALLOCATE) {
      act = log_action::allocate;
    } else if (e.act == rmm::detail::action::FREE) {
      act = log_action::free;
    }
    out.push_back(log_event{act, e.size, e.pointer, e.thread_id, e.stream, e.index});
  }
  return out;
}

}  // namespace fuzz
