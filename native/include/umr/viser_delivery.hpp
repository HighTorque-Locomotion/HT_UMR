#pragma once
#include "umr/viser_buffer.hpp"
#include "umr/viser_transport.hpp"
#include <chrono>
namespace umr {
// Called under the viewer state lock. Transport completion is asynchronous;
// no GUI/physics state is touched from the network thread.
class ViserDelivery {
  struct Client {
    ViserReplayCursor replay;
    ViserMessageBuffer private_messages;
    int64_t private_cursor = -1, public_before_private = -1;
    std::future<bool> writing;
    double next_public = 0, next_private = 0;
  };
  std::map<uint64_t, std::unique_ptr<Client>> clients_;

public:
  ViserMessageBuffer broadcast;
  void connect(uint64_t, ViserReplayCursor);
  void disconnect(uint64_t);
  void send(uint64_t, ViserEnvelope);
  void send_after_broadcast(uint64_t, ViserEnvelope);
  void pump(ViserTransport &, double now);
  void flush();
};
} // namespace umr
