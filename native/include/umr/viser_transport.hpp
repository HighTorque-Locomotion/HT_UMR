#pragma once
#include "umr/viser_wire.hpp"
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
namespace umr {
struct ViserTransportCallbacks {
  std::function<void(uint64_t)> connected, disconnected;
  std::function<void(uint64_t, Value, std::vector<WireBytes>)> message;
};
class ViserTransport {
  struct Impl;
  std::shared_ptr<Impl> impl_;

public:
  ViserTransport(const std::string &host, int port,
                 const std::filesystem::path &client_root,
                 ViserTransportCallbacks);
  ~ViserTransport();
  int port() const;
  void send(uint64_t client, Value messages,
            std::vector<WireBytes> buffers = {});
  std::future<bool> send_tracked(uint64_t client, Value messages,
                                 std::vector<WireBytes> buffers = {});
  void broadcast(Value messages, std::vector<WireBytes> buffers = {});
  void stop();
  void close_client(uint64_t);
};
} // namespace umr
