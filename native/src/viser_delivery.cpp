#include "umr/viser_delivery.hpp"
namespace umr {
void ViserDelivery::connect(uint64_t id, ViserReplayCursor cursor) {
  std::optional<int64_t> floor;
  for (auto &[other, c] : clients_)
    floor = floor ? std::min(*floor, c->replay.last) : c->replay.last;
  broadcast.collect_garbage(floor);
  auto client = std::make_unique<Client>();
  client->replay = cursor;
  clients_[id] = std::move(client);
}
void ViserDelivery::disconnect(uint64_t id) { clients_.erase(id); }
void ViserDelivery::send(uint64_t id, ViserEnvelope message) {
  auto p = clients_.find(id);
  if (p != clients_.end())
    p->second->private_messages.push(std::move(message));
}
void ViserDelivery::send_after_broadcast(uint64_t id, ViserEnvelope message) {
  auto p = clients_.find(id);
  if (p == clients_.end())
    return;
  p->second->public_before_private = broadcast.replay_cursor().backlog_last;
  p->second->next_public = 0;
  p->second->next_private = 0;
  p->second->private_messages.push(std::move(message));
}
void ViserDelivery::flush() {
  for (auto &[id, c] : clients_) {
    c->next_public = 0;
    c->next_private = 0;
  }
}
void ViserDelivery::pump(ViserTransport &transport, double now) {
  for (auto &[id, client] : clients_) {
    auto &c = *client;
    if (c.writing.valid()) {
      if (c.writing.wait_for(std::chrono::seconds(0)) !=
          std::future_status::ready)
        continue;
      if (!c.writing.get())
        continue;
    }
    std::vector<ViserEnvelope> window;
    // Broadcast replay is drained before private commands for a new client.
    // Once replay ends, allow both independent producers to make progress.
    if (!c.replay.pending && c.replay.last >= c.public_before_private &&
        now >= c.next_private) {
      window = c.private_messages.window(c.private_cursor, id, false);
      if (window.size() < 128)
        c.next_private = now + 1. / 60.;
    }
    if (window.empty() && now >= c.next_public) {
      window = broadcast.replay_window(c.replay, id);
      if (window.size() < 128)
        c.next_public = now + 1. / 60.;
    }
    if (!window.empty()) {
      auto [messages, buffers] = flatten_viser_window(window);
      c.writing =
          transport.send_tracked(id, std::move(messages), std::move(buffers));
    }
  }
}
} // namespace umr
