#pragma once
#include "umr/array.hpp"
#include "umr/viser_buffer.hpp"
#include "umr/viser_scene.hpp"
namespace umr {
class ViserPointCloud {
  std::string name_;
  Array points_, colors_;
  bool visible_;
  std::shared_ptr<Value> props_;
  std::shared_ptr<std::vector<WireBytes>> buffers_;

public:
  ViserPointCloud(ViserScene &, std::string name, Array points, Array colors,
                  double size, bool visible = true);
  ViserEnvelope creation(const Value &) const;
  std::optional<ViserEnvelope> points(Array);
  std::optional<ViserEnvelope> colors(Array);
  std::optional<ViserEnvelope> visible(bool);

private:
  std::optional<ViserEnvelope> update(const char *, Array &, Array, size_t);
};
} // namespace umr
