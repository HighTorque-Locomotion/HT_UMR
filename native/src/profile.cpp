#include "umr/profile.hpp"
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string_view>
namespace umr {
using Clock = std::chrono::steady_clock;
struct ProfileState {
  Value report;
  Clock::time_point start;
};
static thread_local ProfileState *current = nullptr;
ProfileRun::ProfileRun() {
  auto *enabled = getenv("UMR_BATCH_PROFILE");
  if (!enabled || std::string_view(enabled) != "1")
    return;
  previous_ = current;
  state_ = new ProfileState{Value::object(), Clock::now()};
  exceptions_ = std::uncaught_exceptions();
  state_->report.set("status", Value::string("ok"));
  state_->report.set("stages", Value::object());
  state_->report.set(
      "note",
      Value::string("Nested stages overlap; do not sum them as wall time."));
  current = state_;
}
ProfileRun::~ProfileRun() {
  if (!state_)
    return;
  current = previous_;
  try {
    if (std::uncaught_exceptions() > exceptions_)
      state_->report.set("status", Value::string("failed"));
    state_->report.set("call_seconds",
                       Value::floating(std::chrono::duration<double>(
                                           Clock::now() - state_->start)
                                           .count()));
    std::cout << "__UMR_STAGE_PROFILE__" << state_->report.json() << std::endl;
  } catch (...) {
  }
  delete state_;
}
ProfileStage::ProfileStage(const char *name) : state_(current), name_(name) {
  if (state_)
    start_ = Clock::now();
}
ProfileStage::~ProfileStage() {
  if (!state_)
    return;
  try {
    auto *stages = state_->report.find("stages");
    auto *entry = stages->find(name_);
    if (!entry) {
      auto v = Value::object();
      v.set("seconds", Value::floating(0));
      v.set("calls", Value::integer("0"));
      stages->set(name_, v);
      entry = stages->find(name_);
    }
    entry->find("seconds")->real +=
        std::chrono::duration<double>(Clock::now() - start_).count();
    auto *count = entry->find("calls");
    count->text = std::to_string(std::stoll(count->text) + 1);
  } catch (...) {
  }
}
} // namespace umr
