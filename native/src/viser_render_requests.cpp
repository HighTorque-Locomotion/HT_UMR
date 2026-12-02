#include "umr/viser_render_requests.hpp"
namespace umr {
void ViserRenderRequests::connect(uint64_t client) {
  std::lock_guard lock(mutex_);
  if (!stopped_)
    connected_.insert(client);
}
std::future<WireBytes> ViserRenderRequests::begin(uint64_t client,
                                                  const std::string &uuid) {
  std::lock_guard lock(mutex_);
  if (stopped_ || !connected_.contains(client))
    throw Error("RuntimeError", "Render request failed: the client "
                                "disconnected before returning a frame.");
  auto [it, ok] = pending_.try_emplace(uuid);
  if (!ok)
    throw Error("ValueError", "Duplicate render request UUID");
  it->second.client = client;
  return it->second.promise.get_future();
}
bool ViserRenderRequests::complete(uint64_t client, const std::string &uuid,
                                   WireBytes bytes) {
  std::lock_guard lock(mutex_);
  auto it = pending_.find(uuid);
  if (it == pending_.end() || it->second.client != client)
    return false;
  it->second.promise.set_value(std::move(bytes));
  pending_.erase(it);
  return true;
}
void ViserRenderRequests::disconnect(uint64_t client) {
  std::lock_guard lock(mutex_);
  connected_.erase(client);
  for (auto it = pending_.begin(); it != pending_.end();)
    if (it->second.client == client) {
      it->second.promise.set_exception(std::make_exception_ptr(
          Error("RuntimeError", "Render request failed: the client "
                                "disconnected before returning a frame.")));
      it = pending_.erase(it);
    } else
      ++it;
}
void ViserRenderRequests::stop() {
  std::lock_guard lock(mutex_);
  stopped_ = true;
  connected_.clear();
  for (auto &[uuid, p] : pending_)
    p.promise.set_exception(std::make_exception_ptr(
        Error("RuntimeError", "Render request failed: the client disconnected "
                              "before returning a frame.")));
  pending_.clear();
}
} // namespace umr
