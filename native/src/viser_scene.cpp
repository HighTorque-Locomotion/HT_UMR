#include "umr/viser_scene.hpp"
#include "umr/viser_capsule.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
namespace umr {
namespace {
template <size_t N> Value numbers(const std::array<double, N> &x) {
  auto v = Value::array();
  for (auto y : x)
    v.items.push_back(Value::floating(y));
  return v;
}
std::string padded(int id) {
  std::ostringstream s;
  s << std::setfill('0') << std::setw(4) << id;
  return s.str();
}
std::array<double, 3> position32(const double *p) {
  // Force the original ndarray(float32) storage rounding before cast_vector
  // promotes back to float64; GCC may elide adjacent narrowing/widening casts.
  volatile float x = p[0], y = p[1], z = p[2];
  return {double(x), double(y), double(z)};
}
std::array<double, 4> quat(const double *m) {
  std::array<double, 4> q;
  mju_mat2Quat(q.data(), m);
  return q;
}
double round7(double x) {
  std::ostringstream s;
  s << std::fixed << std::setprecision(7) << x;
  return std::stod(s.str());
}
} // namespace
Value ViserScene::defaults(const std::string &type) const {
  static Value values = parse_json(
#include "umr/viser_defaults.inc"
  );
  auto p = values.find(type);
  if (!p)
    throw Error("ValueError", "Missing Viser defaults for " + type);
  return *p;
}
Value ViserScene::binary(std::span<const std::byte> bytes,
                         const std::string &dtype) {
  auto v = Value::object();
  v.set("__binary_index", Value::integer(std::to_string(buffers.size())));
  v.set("dtype", Value::string(dtype));
  buffers.emplace_back(bytes.begin(), bytes.end());
  return v;
}
void ViserScene::pose(const std::string &name, std::array<double, 3> position,
                      std::array<double, 4> wxyz, bool position_first) {
  if (!positions.contains(name))
    throw Error("RuntimeError",
                "Cannot assign to 'position' on a removed FrameHandle.");
  auto close = [](const auto &a, const auto &b) {
    for (size_t i = 0; i < a.size(); ++i)
      if (!(a[i] == b[i] ||
            (std::isfinite(b[i]) &&
             std::abs(a[i] - b[i]) <= 1e-8 + 1e-5 * std::abs(b[i]))))
        return false;
    return true;
  };
  auto update = [&](auto &old, const auto &value, const char *field,
                    const char *type) {
    if (close(value, old))
      return;
    auto m = Value::object();
    m.set("name", Value::string(name));
    m.set(field, numbers(value));
    m.set("owner", Value::string(""));
    m.set("type", Value::string(type));
    messages.items.push_back(m);
    old = value;
  };
  auto p = [&] {
    update(positions.at(name), position, "position", "SetPositionMessage");
  };
  auto q = [&] {
    update(orientations.at(name), wxyz, "wxyz", "SetOrientationMessage");
  };
  if (position_first) {
    p();
    q();
  } else {
    q();
    p();
  }
}
void ViserScene::node(const std::string &type, const std::string &raw_name,
                      Value props, std::array<double, 3> position,
                      std::array<double, 4> wxyz, bool virtual_node) {
  const auto name = raw_name.starts_with('/') ? raw_name : "/" + raw_name;
  auto slash = name.find_last_of('/');
  auto parent =
      slash == std::string::npos ? std::string() : name.substr(0, slash);
  if (!parent.empty() && !names.contains(parent))
    node("FrameMessage", parent, defaults("FrameMessage"), {0, 0, 0},
         {1, 0, 0, 0}, true);
  bool replacement = names.contains(name);
  if (replacement)
    replacement_purges[messages.items.size()] = name;
  auto m = Value::object();
  m.set("name", Value::string(name));
  m.set("owner", Value::string(""));
  m.set("virtual", Value::logical(virtual_node));
  m.set("props", std::move(props));
  m.set("type", Value::string(type));
  messages.items.push_back(m);
  names.insert(name);
  positions[name] = {0, 0, 0};
  orientations[name] = {1, 0, 0, 0};
  pose(name, position, wxyz);
  if (replacement) {
    auto reset = [&](const char *type, const char *key, Value value) {
      auto update = Value::object();
      update.set("name", Value::string(name));
      update.set(key, std::move(value));
      update.set("owner", Value::string(""));
      update.set("type", Value::string(type));
      messages.items.push_back(std::move(update));
    };
    reset("SetOrientationMessage", "wxyz", numbers(orientations.at(name)));
    reset("SetPositionMessage", "position", numbers(positions.at(name)));
  }
  m = Value::object();
  m.set("name", Value::string(name));
  m.set("visible", Value::logical(true));
  m.set("owner", Value::string(""));
  m.set("type", Value::string("SetSceneNodeVisibilityMessage"));
  messages.items.push_back(m);
}
void ViserScene::add_model(const mjModel *m, const mjData *d,
                           const std::string &root) {
  std::map<std::pair<double, double>, Cache> capsules;
  for (int g = 0; g < m->ngeom; ++g) {
    int type = m->geom_type[g];
    if (type == mjGEOM_NONE || type == mjGEOM_PLANE)
      continue;
    auto rgba = m->geom_rgba + 4 * g;
    double alpha = std::clamp(double(rgba[3]), 0., 1.);
    if (alpha <= 1e-4)
      continue;
    int body = m->geom_bodyid[g];
    auto body_path = root + "/mujoco/bodies/" + padded(body);
    if (!bodies.contains(body)) {
      node("FrameMessage", body_path, defaults("FrameMessage"),
           position32(d->xpos + 3 * body), quat(d->xmat + 9 * body));
      bodies[body] = body_path;
    }
    auto name = body_path + "/geoms/" + padded(g);
    auto size = m->geom_size + 3 * g;
    std::string kind;
    Value props;
    if (type == mjGEOM_MESH || type == mjGEOM_CAPSULE) {
      kind = "MeshMessage";
      props = defaults(kind);
      if (type == mjGEOM_MESH) {
        int id = m->geom_dataid[g];
        auto vertices = m->mesh_vert + 3 * m->mesh_vertadr[id];
        auto faces = m->mesh_face + 3 * m->mesh_faceadr[id];
        props.set("vertices",
                  binary({reinterpret_cast<const std::byte *>(vertices),
                          size_t(m->mesh_vertnum[id]) * 3 * sizeof(float)},
                         "<f4"));
        props.set("faces",
                  binary({reinterpret_cast<const std::byte *>(faces),
                          size_t(m->mesh_facenum[id]) * 3 * sizeof(uint32_t)},
                         "<u4"));
      } else {
        auto key = std::make_pair(round7(size[0]), round7(size[1]));
        auto p = capsules.find(key);
        if (p == capsules.end())
          p = capsules.emplace(key, make_viser_capsule(2. * size[1], size[0]))
                  .first;
        for (auto &[field, a] : p->second)
          props.set(field, binary({a.data, a.nbytes}, a.dtype));
      }
    } else if (type == mjGEOM_SPHERE || type == mjGEOM_ELLIPSOID) {
      kind = "IcosphereMessage";
      props = defaults(kind);
      props.set("radius",
                Value::floating(type == mjGEOM_SPHERE ? size[0] : 1.));
      if (type == mjGEOM_ELLIPSOID)
        props.set("scale",
                  numbers(std::array<double, 3>{size[0], size[1], size[2]}));
    } else if (type == mjGEOM_BOX) {
      kind = "BoxMessage";
      props = defaults(kind);
      props.set("dimensions", numbers(std::array<double, 3>{
                                  2. * size[0], 2. * size[1], 2. * size[2]}));
    } else if (type == mjGEOM_CYLINDER) {
      kind = "CylinderMessage";
      props = defaults(kind);
      props.set("radius", Value::floating(size[0]));
      props.set("height", Value::floating(2. * size[1]));
    } else
      continue;
    auto color = Value::array();
    for (int k = 0; k < 3; ++k)
      color.items.push_back(Value::integer(std::to_string(
          int(std::nearbyint(std::clamp(double(rgba[k]), 0., 1.) * 255.)))));
    props.set("color", color);
    props.set("opacity", alpha >= .999 ? Value{} : Value::floating(alpha));
    std::array<double, 4> q;
    std::copy_n(m->geom_quat + 4 * g, 4, q.begin());
    node(kind, name, props, position32(m->geom_pos + 3 * g), q);
  }
}
void ViserScene::update_bodies(const mjData *d) {
  for (auto &[id, name] : bodies)
    pose(name, position32(d->xpos + 3 * id), quat(d->xmat + 9 * id), true);
}
} // namespace umr

namespace umr {
void ViserScene::remove_by_name(std::string name) {
  while (name.size() > 1 && name.back() == '/')
    name.pop_back();
  if (!names.contains(name))
    return;
  std::vector<std::string> removed{name};
  for (size_t i = 0; i < removed.size(); ++i)
    for (auto &candidate : names) {
      auto slash = candidate.find_last_of('/');
      if (slash != std::string::npos &&
          candidate.substr(0, slash) == removed[i])
        removed.push_back(candidate);
    }
  for (auto &node : removed) {
    names.erase(node);
    positions.erase(node);
    orientations.erase(node);

    auto message = Value::object();
    message.set("name", Value::string(node));
    message.set("owner", Value::string(""));
    message.set("type", Value::string("RemoveSceneNodeMessage"));
    messages.items.push_back(std::move(message));
  }
}
} // namespace umr
