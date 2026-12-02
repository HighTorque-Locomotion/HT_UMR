#include "umr/viser_buffer.hpp"
#include <algorithm>
#include <set>
namespace umr {
namespace {
struct Meta {
  std::string entity, phase, id, key;
};
std::string field(const Value &v, const char *k) {
  auto p = v.find(k);
  return !p || p->kind == Value::Kind::Null ? "" : p->text;
}
Meta metadata(const Value &message, int64_t counter) {
  static Value schema = parse_json(
#include "umr/viser_message_schema.inc"
  );
  auto type = field(message, "type");
  auto spec = schema.find(type);
  if (!spec)
    throw Error("ValueError", "Unknown Viser message type: " + type);
  Meta m;
  m.entity = field(*spec, "entity");
  m.phase = field(*spec, "phase");
  auto idfield = field(*spec, "id_field");
  m.id = idfield.empty() ? "" : field(message, idfield.c_str());
  if (spec->find("override")->truth()) {
    if (type == "RunJavascriptMessage")
      m.key = "unique:" + std::to_string(counter);
    else if (type == "ScenePointerEnableMessage")
      m.key = type + "-" + field(message, "event_type");
    else if (type == "GetRenderRequestMessage")
      m.key = type + "-" + field(message, "render_uuid");
    else if (type == "FileTransferStartDownload" ||
             type == "FileTransferStartUpload")
      m.key = type + "-" + field(message, "transfer_uuid");
    else if (type == "FileTransferPart")
      m.key = type + "-" + field(message, "transfer_uuid") + "-" +
              field(message, "part_index");
    else if (type == "FileTransferPartAck")
      m.key = type + "-" + field(message, "transfer_uuid") + "-" +
              field(message, "transferred_bytes");
    else if (type == "SetBonePositionMessage" ||
             type == "SetBoneOrientationMessage")
      m.key = type + "-" + field(message, "name") + "-" +
              field(message, "bone_index");
    else if (type == "LocalStorageSetItemMessage" ||
             type == "LocalStorageRemoveItemMessage")
      m.key = "LocalStorageItem-" + field(message, "key");
    else if (type == "LocalStorageGetItemRequestMessage")
      m.key = type + "-" + field(message, "request_uuid");
    else
      throw Error("RuntimeError",
                  "Unknown redundancy override in pinned Viser schema: " + type);
  } else if (!m.entity.empty() && !m.phase.empty() && !idfield.empty()) {
    auto prefix = m.entity + ":" + m.id + ":";
    if (m.phase == "create" || m.phase == "remove")
      m.key = prefix + "create-or-remove";
    else if (m.phase == "update_dict") {
      std::set<std::string> keys;
      for (auto &[k, v] : message.find("updates")->entries)
        keys.insert(k);
      m.key = prefix + "update:";
      bool first = true;
      for (auto &k : keys) {
        if (!first)
          m.key += ",";
        first = false;
        m.key += k;
      }
    } else
      m.key = prefix + "update:" + type;
  } else {
    m.key = type;
    for (auto k : {"name", "uuid"})
      if (auto p = message.find(k); p && p->kind != Value::Kind::Null)
        m.key += "_" + p->text;
  }
  // entity_state_key intentionally excludes create/remove. Phase-less named
  // messages (e.g. interaction bindings) are indexed as scene state.
  if (m.phase != "update_dict" && m.phase != "update_simple") {
    if (m.phase.empty() && message.find("name")) {
      m.entity = "scene";
      m.id = field(message, "name");
    } else if (m.phase != "remove") {
      m.entity.clear();
      m.id.clear();
    }
  }
  return m;
}
} // namespace
void ViserMessageBuffer::erase(int64_t id) {
  auto p = messages_.find(id);
  if (p == messages_.end())
    return;
  auto k = keys_.find(p->second.key);
  if (k != keys_.end() && k->second == id)
    keys_.erase(k);
  messages_.erase(p);
}
void ViserMessageBuffer::push(ViserEnvelope envelope) {
  std::lock_guard lock(mutex_);
  auto meta = metadata(envelope.message, counter_);
  if (meta.phase == "remove") {
    std::vector<int64_t> remove;
    for (auto &[id, e] : messages_)
      if (e.entity == meta.entity && e.id == meta.id && !e.phase.empty())
        remove.push_back(id);
    for (auto id : remove)
      erase(id);
  }
  auto id = counter_++;
  auto old = keys_.find(meta.key);
  if (old != keys_.end())
    erase(old->second);
  keys_[meta.key] = id;
  messages_.emplace(id, Entry{std::move(envelope), meta.key,
                              meta.phase == "remove" ? "" : meta.entity,
                              meta.id, meta.phase});
}
void ViserMessageBuffer::remove_entity_state(const std::string &entity,
                                             const std::string &id) {
  std::lock_guard lock(mutex_);
  std::vector<int64_t> remove;
  for (auto &[i, e] : messages_)
    if (e.entity == entity && e.id == id)
      remove.push_back(i);
  for (auto i : remove)
    erase(i);
}
Value ViserMessageBuffer::audit() const {
  std::lock_guard lock(mutex_);
  auto out = Value::array();
  for (auto &[id, e] : messages_) {
    auto row = Value::object();
    row.set("id", Value::integer(std::to_string(id)));
    row.set("key", Value::string(e.key));
    auto message = e.envelope.message;
    if (e.envelope.live_props)
      message.set("props", *e.envelope.live_props);
    row.set("message", message);
    out.items.push_back(row);
  }
  return out;
}
void ViserMessageBuffer::atomic_start() {
  std::lock_guard lock(mutex_);
  ++atomic_depth_;
}
void ViserMessageBuffer::atomic_end() {
  std::lock_guard lock(mutex_);
  if (!atomic_depth_)
    throw Error("RuntimeError", "Unbalanced Viser atomic end");
  --atomic_depth_;
}
ViserReplayCursor ViserMessageBuffer::replay_cursor() const {
  std::lock_guard lock(mutex_);
  return {-1, counter_ - 1, true};
}
std::vector<ViserEnvelope>
ViserMessageBuffer::replay_window(ViserReplayCursor &cursor, uint64_t client,
                                  bool persistent, size_t limit) {
  std::lock_guard lock(mutex_);
  std::vector<ViserEnvelope> out;
  if (atomic_depth_)
    return out;
  auto boundary = cursor.pending ? std::min(counter_ - 1, cursor.backlog_last)
                                 : counter_ - 1;
  std::vector<int64_t> consumed;
  for (auto p = messages_.upper_bound(cursor.last);
       p != messages_.end() && p->first <= boundary; ++p) {
    cursor.last = p->first;
    consumed.push_back(cursor.last);
    auto &e = p->second.envelope;
    if (!e.excluded_client || *e.excluded_client != client)
      out.push_back(e);
    if (out.size() >= limit)
      break;
  }
  if (out.size() < limit)
    cursor.last = boundary;
  if (!persistent)
    for (auto id : consumed)
      erase(id);
  if (cursor.pending && cursor.last >= cursor.backlog_last) {
    cursor.pending = false;
    auto marker = Value::object();
    marker.set("type", Value::string("ReplayDoneMessage"));
    out.push_back({marker, {}, {}});
  }
  return out;
}
std::vector<ViserEnvelope> ViserMessageBuffer::window(int64_t &cursor,
                                                      uint64_t client,
                                                      bool persistent,
                                                      size_t limit) {
  std::lock_guard lock(mutex_);
  std::vector<ViserEnvelope> out;
  if (atomic_depth_)
    return out;
  std::vector<int64_t> consumed;
  for (auto p = messages_.upper_bound(cursor); p != messages_.end(); ++p) {
    cursor = p->first;
    consumed.push_back(cursor);
    auto &e = p->second.envelope;
    if (!e.excluded_client || *e.excluded_client != client)
      out.push_back(e);
    if (out.size() >= limit)
      break;
  }
  if (out.size() < limit)
    cursor = counter_ - 1;
  if (!persistent)
    for (auto id : consumed)
      erase(id);
  return out;
}
std::pair<Value, std::vector<WireBytes>>
flatten_viser_window(const std::vector<ViserEnvelope> &window) {
  auto messages = Value::array();
  std::vector<WireBytes> buffers;
  for (auto &envelope : window) {
    auto message = envelope.message;
    if (envelope.live_props)
      message.set("props", *envelope.live_props);
    auto visit = [&](auto &&self, Value &v) -> void {
      if (v.kind == Value::Kind::Object) {
        auto index = v.find("__binary_index"), dtype = v.find("dtype");
        if (index && dtype) {
          auto i = std::stoull(index->text);
          if (!envelope.buffers || i >= envelope.buffers->size())
            throw Error("IndexError", "Viser binary reference out of range");
          *index = Value::integer(std::to_string(buffers.size()));
          buffers.push_back(envelope.buffers->at(i));
          return;
        }
        for (auto &[k, x] : v.entries)
          self(self, x);
      } else if (v.kind == Value::Kind::Array)
        for (auto &x : v.items)
          self(self, x);
    };
    visit(visit, message);
    messages.items.push_back(std::move(message));
  }
  return {messages, buffers};
}
} // namespace umr

namespace umr {
void ViserMessageBuffer::collect_garbage(std::optional<int64_t> floor,
                                         bool force) {
  std::lock_guard lock(mutex_);
  std::set<std::pair<std::string, std::string>> removed;
  std::vector<int64_t> ids;
  for (auto &[id, e] : messages_)
    if (e.phase == "remove") {
      auto meta = metadata(e.envelope.message, id);
      removed.emplace(meta.entity, meta.id);
      if (force || !floor || id <= *floor)
        ids.push_back(id);
    }
  for (auto &[id, e] : messages_)
    if (!e.entity.empty() && removed.contains({e.entity, e.id}))
      ids.push_back(id);
  for (auto id : ids)
    erase(id);
}
} // namespace umr
