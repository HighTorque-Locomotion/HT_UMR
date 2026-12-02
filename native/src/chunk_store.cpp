#include "umr/chunk_store.hpp"
#include "umr/profile.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unistd.h>
namespace umr {
namespace fs = std::filesystem;
namespace {
std::string filename(size_t index) {
  std::ostringstream s;
  s << std::setw(8) << std::setfill('0') << index << ".npy";
  return s.str();
}
} // namespace
ChunkStore::ChunkStore(const fs::path &path, size_t frames)
    : path_(path), frames_(frames) {
  if (fs::exists(path_))
    throw Error("FileExistsError", path_.string());
  auto parent = path_.parent_path();
  if (parent.empty())
    parent = ".";
  fs::create_directories(parent);
  std::string pattern =
      (parent / ("." + path_.filename().string() + ".XXXXXX")).string();
  std::vector<char> name(pattern.begin(), pattern.end());
  name.push_back(0);
  if (!mkdtemp(name.data()))
    throw Error("OSError", "Cannot create chunk staging directory");
  temporary_ = name.data();
}
ChunkStore::~ChunkStore() {
  slots_.clear();
  if (!temporary_.empty()) {
    std::error_code ec;
    fs::remove_all(temporary_, ec);
  }
}
void ChunkStore::write(const std::string &key, size_t start, size_t end,
                       const Array &value) {
  ProfileStage profile("cache_chunk_write");
  if (finished_)
    throw Error("ValueError", "Chunk store already published");
  validate_array(value);
  if (value.shape.empty())
    throw Error("ValueError", "Chunk arrays require a frame dimension");
  auto it = std::find_if(slots_.begin(), slots_.end(),
                         [&](const auto &s) { return s.key == key; });
  size_t written = it == slots_.end() ? 0 : it->written;
  if (start != written || end > frames_ || end <= start ||
      value.shape[0] != end - start)
    throw Error("ValueError",
                "Chunks must cover arrays consecutively without gaps");
  if (it == slots_.end()) {
    auto shape = value.shape;
    shape[0] = frames_;
    auto target =
        allocate_npy(temporary_ / filename(slots_.size()), value.dtype, shape);
    slots_.push_back({key, target, 0});
    it = std::prev(slots_.end());
  }
  auto &target = it->array;
  if (target.dtype != value.dtype ||
      target.shape.size() != value.shape.size() ||
      !std::equal(target.shape.begin() + 1, target.shape.end(),
                  value.shape.begin() + 1))
    throw Error("ValueError", "Chunk shape/dtype changed");
  size_t offset = start * static_cast<size_t>(target.strides[0]);
  auto *output = const_cast<std::byte *>(target.data) + offset;
  if (!value.fortran || value.shape.size() < 2) {
    if (value.nbytes)
      std::memcpy(output, value.data, value.nbytes);
  } else if (value.itemsize) {
    size_t count = value.nbytes / value.itemsize;
    for (size_t linear = 0; linear < count; ++linear) {
      size_t index = linear, input = 0;
      for (size_t a = value.shape.size(); a-- > 0;) {
        input += (index % value.shape[a]) * value.strides[a];
        index /= value.shape[a];
      }
      std::memcpy(output + linear * value.itemsize, value.data + input,
                  value.itemsize);
    }
  }
  it->written = end;
}
Array ChunkStore::array(const std::string &key) const {
  auto it = std::find_if(slots_.begin(), slots_.end(),
                         [&](const auto &s) { return s.key == key; });
  if (it == slots_.end() || it->written != frames_)
    throw Error("ValueError", "Array is incomplete");
  return it->array;
}
void ChunkStore::finish(const Cache &payload) {
  ProfileStage profile("cache_publish");
  if (finished_)
    throw Error("ValueError", "Chunk store already published");
  for (auto &slot : slots_)
    if (slot.written != frames_)
      throw Error("ValueError", "Cannot publish incomplete source arrays");
  auto members = Value::object();
  for (size_t i = 0; i < slots_.size(); ++i)
    members.set(slots_[i].key, Value::string(filename(i)));
  for (auto &[key, value] : payload) {
    auto it = std::find_if(slots_.begin(), slots_.end(),
                           [&](const auto &s) { return s.key == key; });
    if (it != slots_.end()) {
      const auto &a = it->array;
      bool same_owner = !a.owner.owner_before(value.owner) &&
                        !value.owner.owner_before(a.owner);
      if (!same_owner || !value.nbytes || !a.nbytes ||
          value.data >= a.data + a.nbytes ||
          a.data >= value.data + value.nbytes)
        throw Error("ValueError",
                    "Published chunk array must share the original buffer");
      continue;
    }
    auto file = filename(members.entries.size());
    write_npy(temporary_ / file, value);
    members.set(key, Value::string(file));
  }
  for (auto &s : slots_)
    flush_array(s.array);
  auto manifest = Value::object();
  manifest.set("version", Value::integer("1"));
  manifest.set("arrays", members);
  std::ofstream file(temporary_ / "manifest.json");
  file << manifest.json() << '\n';
  file.close();
  if (!file)
    throw Error("OSError", "Cannot write chunk manifest");
  fs::rename(temporary_, path_);
  temporary_.clear();
  finished_ = true;
}
} // namespace umr
