#include "umr/character.hpp"
#include "umr/numerics.hpp"
#include "umr/pickle.hpp"
#include "umr/value.hpp"
#include <ATen/TensorIndexing.h>
#include <fstream>
#include <functional>
#include <libxml/parser.h>
#include <libxml/tree.h>
#include <memory>
#include <sstream>
namespace umr {
namespace {
using at::indexing::Slice;
std::string property(xmlNode *n, const char *key) {
  auto *value = xmlGetProp(n, BAD_CAST key);
  if (!value)
    return {};
  std::string out(reinterpret_cast<char *>(value));
  xmlFree(value);
  return out;
}
bool is(xmlNode *n, const char *name) {
  return n && n->type == XML_ELEMENT_NODE &&
         xmlStrEqual(n->name, BAD_CAST name);
}
xmlNode *child(xmlNode *n, const char *name) {
  for (auto *p = n ? n->children : nullptr; p; p = p->next)
    if (is(p, name))
      return p;
  return nullptr;
}
std::vector<double> numbers(const std::string &s) {
  std::istringstream input(s);
  std::vector<double> out;
  double x;
  while (input >> x)
    out.push_back(x);
  return out;
}
void require(bool test, const char *message) {
  if (!test)
    throw Error("AssertionError", message);
}
at::Tensor normalize_vector(at::Tensor x) {
  return x / at::norm(x, 2, {-1}, false).clamp_min(1e-9).unsqueeze(-1);
}
at::Tensor axis_quat(at::Tensor axis, at::Tensor angle) {
  auto theta = (angle / 2).unsqueeze(-1);
  return normalize_vector(
      at::cat({normalize_vector(axis) * theta.sin(), theta.cos()}, -1));
}
at::Tensor exp_quat(at::Tensor x) {
  auto angle = at::norm(x, 2, {-1}, false);
  auto axis = x / angle.unsqueeze(-1);
  angle = at::atan2(angle.sin(), angle.cos());
  auto fallback = at::zeros_like(x);
  fallback.index_put_({at::indexing::Ellipsis, -1}, 1);
  auto mask = angle.abs() > 1e-5;
  angle = at::where(mask, angle, at::zeros_like(angle));
  axis = at::where(mask.unsqueeze(-1), axis, fallback);
  return axis_quat(axis, angle);
}
at::Tensor multiply_quat(at::Tensor a, at::Tensor b) {
  auto x1 = a.select(-1, 0), y1 = a.select(-1, 1), z1 = a.select(-1, 2),
       w1 = a.select(-1, 3);
  auto x2 = b.select(-1, 0), y2 = b.select(-1, 1), z2 = b.select(-1, 2),
       w2 = b.select(-1, 3);
  auto ww = (z1 + x1) * (x2 + y2), yy = (w1 - y1) * (w2 + z2),
       zz = (w1 + y1) * (w2 - z2);
  auto xx = ww + yy + zz;
  auto qq = 0.5 * (xx + (z1 - x1) * (x2 - y2));
  auto w = qq - ww + (z1 - y1) * (y2 - z2), x = qq - xx + (x1 + w1) * (x2 + w2);
  auto y = qq - yy + (w1 - x1) * (y2 + z2), z = qq - zz + (z1 + y1) * (w2 - x2);
  return at::stack({x, y, z, w}, -1);
}
at::Tensor rotate(at::Tensor q, at::Tensor v) {
  auto xyz = q.slice(-1, 0, 3), w = q.slice(-1, 3, 4);
  auto t = 2 * at::cross(xyz, v, -1);
  return v + w * t + at::cross(xyz, t, -1);
}
double scalar(const Pickle &p) {
  if (!p)
    throw Error("KeyError", "missing character scalar");
  if (p->array)
    return array_tensor(*p->array).item<double>();
  if (p->kind == PickleValue::Kind::Float)
    return p->real;
  if (p->kind == PickleValue::Kind::Integer)
    return p->integer;
  if (p->kind == PickleValue::Kind::Bool)
    return p->boolean;
  return std::stod(p->text);
}
at::Tensor frames(const Pickle &p) {
  if (!p)
    throw Error("KeyError", "frames");
  if (p->array)
    return array_tensor(*p->array).to(at::kFloat);
  if (p->kind == PickleValue::Kind::List ||
      p->kind == PickleValue::Kind::Tuple) {
    std::vector<at::Tensor> rows;
    for (auto &v : p->items)
      rows.push_back(frames(v));
    if (rows.empty())
      return at::empty({0}, at::kFloat);
    return at::stack(rows);
  }
  return at::scalar_tensor(scalar(p), at::kFloat);
}
} // namespace
CharacterMotion read_character_motion(const std::filesystem::path &path) {
  auto payload = read_pickle(path);
  CharacterMotion out;
  out.frames = frames(payload->find("frames"));
  out.fps = scalar(payload->find("fps"));
  if (auto loop = payload->find("loop_mode"))
    out.loop_mode = scalar(loop);
  out.source = std::filesystem::weakly_canonical(path);
  return out;
}
std::vector<std::pair<std::string, CharacterMotion>>
read_character_collection(const std::filesystem::path &input,
                          const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  auto resolve = [&](const fs::path &p, const fs::path &base) {
    if (p.is_absolute())
      return fs::weakly_canonical(p);
    if (!base.empty() && fs::exists(base / p))
      return fs::weakly_canonical(base / p);
    return fs::weakly_canonical(root / p);
  };
  std::function<std::vector<std::pair<std::string, CharacterMotion>>(fs::path,
                                                                     int)>
      load;
  load =
      [&](fs::path p,
          int depth) -> std::vector<std::pair<std::string, CharacterMotion>> {
    if (depth > 990)
      throw Error("RecursionError", "maximum recursion depth exceeded");
    p = resolve(p, {});
    auto suffix = p.extension().string();
    for (char &c : suffix)
      c = std::tolower(static_cast<unsigned char>(c));
    if (suffix == ".pkl")
      return {{p.stem().string(), read_character_motion(p)}};
    if (suffix == ".yaml" || suffix == ".yml") {
      std::ifstream file(p);
      if (!file)
        throw Error("FileNotFoundError", p.string());
      std::ostringstream text;
      text << file.rdbuf();
      auto payload = parse_yaml(text.str());
      if (payload.kind == Value::Kind::Object) {
        auto *env = payload.find("env_name");
        if (env && env->kind == Value::Kind::String &&
            env->text == "view_motion") {
          auto *motion = payload.find("motion_file");
          if (!motion)
            throw Error("KeyError",
                        p.string() + " does not contain motion_file.");
          if (motion->kind != Value::Kind::String)
            throw Error("TypeError", "expected path string");
          return load(resolve(motion->text, p.parent_path()), depth + 1);
        }
        if (auto *motions = payload.find("motions")) {
          // Iterating a dict or string yields scalar keys/characters, all
          // skipped by the reference's isinstance(entry, dict) guard.
          if (motions->kind == Value::Kind::Object ||
              motions->kind == Value::Kind::String)
            return {};
          if (motions->kind != Value::Kind::Array)
            throw Error("TypeError", "motions must be iterable");
          for (auto &entry : motions->items) {
            if (entry.kind != Value::Kind::Object)
              continue;
            auto *motion = entry.find("file");
            if (!motion || !motion->truth())
              continue;
            if (motion->kind != Value::Kind::String)
              throw Error("TypeError", "expected path string");
            read_character_motion(resolve(motion->text, p.parent_path()));
            // Frozen reference uses an undefined global after loading this
            // file.
            throw Error("NameError", "name 'RMP_ROOT' is not defined");
          }
          return {};
        }
      }
    }
    throw Error("ValueError",
                "Unsupported MimicKit motion source: " + p.string());
  };
  return load(input, 0);
}
CharacterSkeleton read_character_skeleton(const std::filesystem::path &path) {
  auto *raw = xmlReadFile(path.c_str(), nullptr, XML_PARSE_NONET);
  if (!raw)
    throw Error("ParseError", "Cannot parse character XML");
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(raw, xmlFreeDoc);
  auto *root = xmlDocGetRootElement(raw), *world = child(root, "worldbody");
  require(world, "worldbody is required");
  auto *body = child(world, "body");
  require(body, "root body is required");
  std::string default_type = "hinge";
  if (auto *defaults = child(root, "default"))
    for (auto *p = defaults->children; p; p = p->next)
      if (is(p, "default") && property(p, "class") == "body")
        if (auto *joint = child(p, "joint")) {
          default_type = property(joint, "type");
          break;
        }
  CharacterSkeleton out;
  std::function<void(xmlNode *, int)> add = [&](xmlNode *node, int parent) {
    int id = out.joints.size();
    CharacterJoint joint;
    joint.parent = parent;
    joint.name = property(node, "name");
    joint.offset = out.dofs;
    if (xmlHasProp(node, BAD_CAST "pos")) {
      auto v = numbers(property(node, "pos"));
      if (v.size() != 3)
        throw Error("ValueError", "body position must have three values");
      for (int i = 0; i < 3; ++i)
        joint.translation[i] = v[i];
    }
    if (xmlHasProp(node, BAD_CAST "quat")) {
      auto v = numbers(property(node, "quat"));
      if (v.size() != 4)
        throw Error("ValueError", "body quaternion must have four values");
      std::array<double, 4> q{v[1], v[2], v[3], v[0]};
      double norm = std::sqrt(dot(q.data(), 1, q.data(), 1, 4));
      for (int i = 0; i < 4; ++i)
        joint.rotation[i] = q[i] / norm;
    }
    if (id) {
      std::vector<xmlNode *> joints;
      for (auto *p = node->children; p; p = p->next)
        if (is(p, "joint"))
          joints.push_back(p);
      require(joints.empty() || joints.size() == 1 || joints.size() == 3,
              "Series joints are not supported.");
      for (auto *p : joints) {
        std::string type =
            xmlHasProp(p, BAD_CAST "type") ? property(p, "type") : default_type;
        require(type == "hinge", "Unsupported joint type");
        for (auto x : numbers(property(p, "pos")))
          require(x == 0, "Joint offsets are not supported");
      }
      joint.dimension = joints.size();
      if (joints.size() == 1) {
        auto axis = numbers(property(joints[0], "axis"));
        if (axis.size() != 3)
          throw Error("ValueError", "hinge axis must have three values");
        for (int i = 0; i < 3; ++i)
          joint.axis[i] = axis[i];
      }
    }
    out.dofs += joint.dimension;
    out.joints.push_back(joint);
    for (auto *p = node->children; p; p = p->next)
      if (is(p, "body"))
        add(p, id);
  };
  add(body, -1);
  return out;
}
CharacterTransforms character_transforms(const CharacterSkeleton &s,
                                         at::Tensor input) {
  input = input.to(at::kFloat);
  auto root = input.slice(1, 0, 3), rotation = exp_quat(input.slice(1, 3, 6));
  auto dof = input.slice(1, 6);
  std::vector<at::Tensor> positions{root}, rotations{rotation};
  CharacterTransforms out;
  for (auto &j : s.joints)
    out.names.push_back(j.name);
  for (size_t i = 1; i < s.joints.size(); ++i) {
    auto &j = s.joints[i];
    auto joint_rot = at::zeros({input.size(0), 4}, input.options());
    if (j.dimension == 3)
      joint_rot.copy_(exp_quat(dof.slice(1, j.offset, j.offset + 3)));
    else if (j.dimension == 1) {
      auto axis =
          at::from_blob(const_cast<float *>(j.axis.data()), {3}, at::kFloat)
              .expand({input.size(0), 3});
      joint_rot.copy_(
          axis_quat(axis, dof.slice(1, j.offset, j.offset + 1).squeeze(-1)));
    } else
      joint_rot.select(1, 3).fill_(1);
    auto &parent_position = positions.at(j.parent),
         &parent_rotation = rotations.at(j.parent);
    auto local_position =
        at::from_blob(const_cast<float *>(j.translation.data()), {3},
                      at::kFloat)
            .expand(parent_position.sizes());
    auto local_rotation =
        at::from_blob(const_cast<float *>(j.rotation.data()), {4}, at::kFloat)
            .expand(parent_rotation.sizes());
    positions.push_back(parent_position +
                        rotate(parent_rotation, local_position));
    rotations.push_back(multiply_quat(
        parent_rotation, multiply_quat(local_rotation, joint_rot)));
  }
  out.positions = at::stack(positions, -2);
  out.rotations = at::stack(rotations, -2);
  return out;
}
at::Tensor character_quat_matrix(at::Tensor q) {
  auto i = q.select(-1, 0), j = q.select(-1, 1), k = q.select(-1, 2),
       w = q.select(-1, 3);
  // Match TorchScript's scalar reverse operators, including NaN sign bits.
  auto s = (q * q).sum(-1).reciprocal() * 2.0;
  auto matrix = at::stack(
      {-(s * (j * j + k * k)) + 1, s * (i * j - k * w), s * (i * k + j * w),
       s * (i * j + k * w), -(s * (i * i + k * k)) + 1, s * (j * k - i * w),
       s * (i * k - j * w), s * (j * k + i * w), -(s * (i * i + j * j)) + 1},
      -1);
  auto shape = q.sizes().vec();
  shape.pop_back();
  shape.push_back(3);
  shape.push_back(3);
  return matrix.reshape(shape);
}
} // namespace umr
