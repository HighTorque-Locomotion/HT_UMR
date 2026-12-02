#pragma once
#include "umr/value.hpp"
#include <chrono>
#include <utility>
namespace umr {
struct ProfileState;
class ProfileRun {
  ProfileState *state_ = nullptr;
  ProfileState *previous_ = nullptr;
  int exceptions_ = 0;

public:
  ProfileRun();
  ~ProfileRun();
  ProfileRun(const ProfileRun &) = delete;
};
class ProfileStage {
  ProfileState *state_;
  const char *name_;
  std::chrono::steady_clock::time_point start_;

public:
  explicit ProfileStage(const char *);
  ~ProfileStage();
  ProfileStage(const ProfileStage &) = delete;
};
template <class F> decltype(auto) profile_call(const char *name, F &&function) {
  ProfileStage stage(name);
  return std::forward<F>(function)();
}
} // namespace umr
