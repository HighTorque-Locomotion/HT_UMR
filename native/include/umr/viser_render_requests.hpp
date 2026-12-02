#pragma once
#include "umr/viser_wire.hpp"
#include <future>
#include <map>
#include <mutex>
#include <set>
namespace umr {
class ViserRenderRequests {
  struct Pending {
    uint64_t client;
    std::promise<WireBytes> promise;
  };
  std::mutex mutex_;
  std::map<std::string, Pending> pending_;
  std::set<uint64_t> connected_;
  bool stopped_ = false;

public:
  void connect(uint64_t);
  std::future<WireBytes> begin(uint64_t, const std::string &uuid);
  bool complete(uint64_t, const std::string &uuid, WireBytes);
  void disconnect(uint64_t);
  void stop();
};
} // namespace umr
