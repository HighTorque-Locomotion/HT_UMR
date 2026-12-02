#pragma once
#include <stdexcept>
#include <vector>
namespace umr {
// Nonnegative int32 face IDs; reproduces CPython 3.12 insertion/iteration
// order. No deletion is needed by mesh binding. This is native code, not
// CPython linkage.
class FaceSet {
  std::vector<int> table_ = std::vector<int>(8, -1);
  size_t used_ = 0;
  void clean_insert(int key) {
    size_t mask = table_.size() - 1, perturb = key,
           i = static_cast<size_t>(key) & mask;
    while (true) {
      if (table_[i] < 0) {
        table_[i] = key;
        return;
      }
      if (i + 9 <= mask)
        for (size_t j = 1; j <= 9; ++j)
          if (table_[i + j] < 0) {
            table_[i + j] = key;
            return;
          }
      perturb >>= 5;
      i = (i * 5 + 1 + perturb) & mask;
    }
  }
  void resize() {
    size_t size = 8, minused = used_ * (used_ > 50000 ? 2 : 4);
    while (size <= minused)
      size *= 2;
    auto old = std::move(table_);
    table_.assign(size, -1);
    for (int key : old)
      if (key >= 0)
        clean_insert(key);
  }

public:
  void add(int key) {
    if (key < 0)
      throw std::invalid_argument("negative face ID");
    size_t mask = table_.size() - 1, perturb = key,
           i = static_cast<size_t>(key) & mask;
    while (true) {
      size_t probes = i + 9 <= mask ? 9 : 0;
      for (size_t j = 0; j <= probes; ++j) {
        int &entry = table_[i + j];
        if (entry == key)
          return;
        if (entry < 0) {
          entry = key;
          ++used_;
          if (used_ * 5 >= mask * 3)
            resize();
          return;
        }
      }
      perturb >>= 5;
      i = (i * 5 + 1 + perturb) & mask;
    }
  }
  std::vector<int> values() const {
    std::vector<int> v;
    for (int x : table_)
      if (x >= 0)
        v.push_back(x);
    return v;
  }
  bool empty() const { return used_ == 0; }
};
} // namespace umr
