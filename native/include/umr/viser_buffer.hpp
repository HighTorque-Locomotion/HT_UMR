#pragma once
#include "umr/viser_wire.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <optional>
namespace umr {
struct ViserEnvelope {
  Value message;
  std::shared_ptr<const std::vector<WireBytes>> buffers;
  std::optional<uint64_t> excluded_client;
  // Gui create messages retain live props until serialization, as Viser does.
  // Access is serialized by the owning viewer's state lock.
  std::shared_ptr<const Value> live_props;
};
struct ViserReplayCursor {
  int64_t last = -1, backlog_last = -1;
  bool pending = true;
};
class ViserMessageBuffer {
  struct Entry {
    ViserEnvelope envelope;
    std::string key, entity, id, phase;
  };
  std::map<int64_t, Entry> messages_;
  std::map<std::string, int64_t> keys_;
  mutable std::mutex mutex_;
  int64_t counter_ = 0;
  size_t atomic_depth_ = 0;
  void erase(int64_t);

public:
  void push(ViserEnvelope);
  void remove_entity_state(const std::string &entity, const std::string &id);
  Value audit() const;
  void collect_garbage(std::optional<int64_t> floor = {}, bool force = false);
  void atomic_start();
  void atomic_end();
  ViserReplayCursor replay_cursor() const;
  std::vector<ViserEnvelope> replay_window(ViserReplayCursor &, uint64_t client,
                                           bool persistent = true,
                                           size_t limit = 128);
  std::vector<ViserEnvelope> window(int64_t &cursor, uint64_t client,
                                    bool persistent = true, size_t limit = 128);
};
// Flatten referenced per-envelope arrays to one hybrid-wire binary table.
std::pair<Value, std::vector<WireBytes>>
flatten_viser_window(const std::vector<ViserEnvelope> &);
} // namespace umr
