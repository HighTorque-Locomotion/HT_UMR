#pragma once
#include "umr/array.hpp"
namespace umr {
class ChunkStore {
  struct Slot {
    std::string key;
    Array array;
    size_t written = 0;
  };
  std::filesystem::path path_, temporary_;
  size_t frames_;
  std::vector<Slot> slots_;
  bool finished_ = false;

public:
  ChunkStore(const std::filesystem::path &path, size_t frames);
  ~ChunkStore();
  ChunkStore(const ChunkStore &) = delete;
  ChunkStore &operator=(const ChunkStore &) = delete;
  void write(const std::string &key, size_t start, size_t end,
             const Array &value);
  Array array(const std::string &key) const;
  void finish(const Cache &payload);
};
} // namespace umr
