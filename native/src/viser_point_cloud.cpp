#include "umr/viser_point_cloud.hpp"
#include <cstring>
namespace umr {
namespace {
Value reference(size_t index, const std::string &dtype) {
  auto v = Value::object();
  v.set("__binary_index", Value::integer(std::to_string(index)));
  v.set("dtype", Value::string(dtype));
  return v;
}
WireBytes bytes(const Array &a) {
  if (!a.nbytes)
    return {};
  return {a.data, a.data + a.nbytes};
}
bool equal(const Array &a, const Array &b) {
  if (a.shape != b.shape || a.dtype != b.dtype || a.nbytes != b.nbytes)
    return false;
  if (a.dtype == "<f4") {
    for (size_t i = 0; i < a.nbytes; i += 4) {
      float x, y;
      std::memcpy(&x, a.data + i, 4);
      std::memcpy(&y, b.data + i, 4);
      if (x != y)
        return false;
    }
    return true;
  }
  return a.nbytes == 0 || std::memcmp(a.data, b.data, a.nbytes) == 0;
}
} // namespace
ViserPointCloud::ViserPointCloud(ViserScene &scene, std::string name,
                                 Array points, Array colors, double size,
                                 bool visible)
    : name_(std::move(name)), points_(std::move(points)),
      colors_(std::move(colors)), visible_(visible),
      props_(std::make_shared<Value>(scene.defaults("PointCloudMessage"))),
      buffers_(std::make_shared<std::vector<WireBytes>>()) {
  if (points_.dtype != "<f4" || colors_.dtype != "|u1" || points_.fortran ||
      colors_.fortran)
    throw Error(
        "ValueError",
        "Viser point-cloud input must be C-order float32 points and uint8 RGB");
  props_->set("points", reference(0, points_.dtype));
  props_->set("colors", reference(1, colors_.dtype));
  props_->set("point_size", Value::floating(size));
  buffers_->push_back(bytes(points_));
  buffers_->push_back(bytes(colors_));
  scene.node("PointCloudMessage", name_, *props_);
  if (!visible_)
    scene.messages.items.back().set("visible", Value::logical(false));
}
ViserEnvelope ViserPointCloud::creation(const Value &message) const {
  return {message, buffers_, {}, {}};
}
std::optional<ViserEnvelope> ViserPointCloud::update(const char *field,
                                                     Array &old, Array value,
                                                     size_t slot) {
  if (value.dtype != old.dtype || value.fortran)
    throw Error("ValueError", "Viser point-cloud update dtype/order mismatch");
  if (equal(old, value))
    return {};
  old = std::move(value);
  auto snapshot = std::make_shared<std::vector<WireBytes>>();
  snapshot->push_back(bytes(old));
  auto updates = Value::object();
  updates.set(field, reference(0, old.dtype));
  auto message = Value::object();
  message.set("name", Value::string(name_));
  message.set("updates", updates);
  message.set("owner", Value::string(""));
  message.set("type", Value::string("SceneNodeUpdateMessage"));
  return ViserEnvelope{message, snapshot, {}, {}};
}
std::optional<ViserEnvelope> ViserPointCloud::points(Array a) {
  return update("points", points_, std::move(a), 0);
}
std::optional<ViserEnvelope> ViserPointCloud::colors(Array a) {
  return update("colors", colors_, std::move(a), 1);
}
std::optional<ViserEnvelope> ViserPointCloud::visible(bool enabled) {
  if (visible_ == enabled)
    return {};
  visible_ = enabled;
  auto m = Value::object();
  m.set("name", Value::string(name_));
  m.set("visible", Value::logical(enabled));
  m.set("owner", Value::string(""));
  m.set("type", Value::string("SetSceneNodeVisibilityMessage"));
  return ViserEnvelope{m, {}, {}, {}};
}
} // namespace umr
