// BVH hierarchy/channel reader and double-precision Hamilton-quaternion FK.
// Differential reference: GMR 81ce42e LAFAN reader; no Python at runtime.
#include "umr/lafan.hpp"
#include "umr/source_cache.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numbers>
#include <sstream>
namespace umr {
namespace {
using Q = std::array<double, 4>;
using V = std::array<double, 3>;
Q product(const Q &a, const Q &b) {
  return {b[0] * a[0] - b[1] * a[1] - b[2] * a[2] - b[3] * a[3],
          b[0] * a[1] + b[1] * a[0] - b[2] * a[3] + b[3] * a[2],
          b[0] * a[2] + b[1] * a[3] + b[2] * a[0] - b[3] * a[1],
          b[0] * a[3] - b[1] * a[2] + b[2] * a[1] + b[3] * a[0]};
}
V cross(const V &a, const V &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
V rotate(const Q &q, const V &v) {
  V axis{q[1], q[2], q[3]}, t = cross(axis, v), r;
  for (auto &x : t)
    x = 2. * x;
  auto c = cross(axis, t);
  for (int k = 0; k < 3; ++k)
    r[k] = (v[k] + q[0] * t[k]) + c[k];
  return r;
}
Q axis_angle(char axis, double degrees) {
  double radians = degrees * (std::numbers::pi / 180.);
  double s = std::sin(radians / 2.), c = std::cos(radians / 2.);
  return {c, s * (axis == 'x' ? 1. : 0.), s * (axis == 'y' ? 1. : 0.),
          s * (axis == 'z' ? 1. : 0.)};
}
template <class T>
Array array(const std::vector<T> &v, const char *dtype,
            std::vector<size_t> shape) {
  std::vector<std::byte> bytes(v.size() * sizeof(T));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return make_array(dtype, std::move(shape), false, std::move(bytes));
}
} // namespace
LafanMotion read_lafan_motion(const std::filesystem::path &path) {
  std::ifstream in(path);
  if (!in)
    throw Error("FileNotFoundError", path.string());
  LafanMotion out;
  std::vector<V> offsets;
  std::vector<double> rows;
  std::string line, order;
  int active = -1, channels = 0;
  bool end_site = false, in_frames = false;
  size_t count = 0;
  while (std::getline(in, line)) {
    std::istringstream input(line);
    std::vector<std::string> t;
    for (std::string token; input >> token;)
      t.push_back(token);
    if (t.empty())
      continue;
    if (t[0] == "HIERARCHY" || t[0] == "MOTION" || t[0] == "{")
      continue;
    if (t[0] == "ROOT" || t[0] == "JOINT") {
      out.names.push_back(t.at(1));
      out.parents.push_back(active);
      offsets.push_back({0, 0, 0});
      active = int(out.names.size()) - 1;
    } else if (t[0] == "}") {
      if (end_site)
        end_site = false;
      else
        active = out.parents.at(active);
    } else if (t[0] == "End")
      end_site = true;
    else if (t[0] == "OFFSET") {
      if (!end_site)
        for (int k = 0; k < 3; ++k)
          offsets.at(active)[k] = std::stod(t.at(k + 1));
    } else if (t[0] == "CHANNELS") {
      channels = std::stoi(t.at(1));
      if (order.empty()) {
        size_t start = channels == 3 ? 2 : 5;
        for (size_t k = start; k < start + 3; ++k) {
          auto &name = t.at(k);
          if (name != "Xrotation" && name != "Yrotation" && name != "Zrotation")
            throw Error("ValueError", "Invalid BVH rotation channel");
          order += char(name[0] - 'A' + 'a');
        }
      }
    } else if (t[0] == "Frames:") {
      out.frames = std::stoull(t.at(1));
      in_frames = true;
    } else if (t[0] == "Frame" && t.at(1) == "Time:")
      continue;
    else if (in_frames) {
      size_t expected = channels == 3   ? 3 + out.names.size() * 3
                        : channels == 6 ? out.names.size() * 6
                        : channels == 9 ? 3 + (out.names.size() - 1) * 9
                                        : 0;
      if (t.size() != expected)
        throw Error("ValueError", "Invalid BVH frame width");
      for (auto &v : t)
        rows.push_back(std::stod(v));
      ++count;
    } else
      throw Error("ValueError", "Unrecognized BVH record");
  }
  const size_t joints = out.names.size(), frames = out.frames;
  size_t width = channels == 3   ? 3 + joints * 3
                 : channels == 6 ? joints * 6
                 : channels == 9 ? 3 + (joints - 1) * 9
                                 : 0;
  if (!width || !joints || order.size() != 3 || count > frames ||
      rows.size() != count * width)
    throw Error("ValueError", "Invalid BVH frame/channel shape");
  if (!frames)
    throw Error("UnboundLocalError",
                "No result frame exists in the LAFAN input");
  std::vector<Q> local(frames * joints), global(local.size());
  std::vector<V> pos(local.size()), world(local.size());
  for (size_t f = 0; f < frames; ++f)
    for (size_t j = 0; j < joints; ++j) {
      auto row = f < count ? rows.data() + f * width : nullptr;
      V angles{};
      auto &p = pos[f * joints + j];
      p = offsets[j];
      if (!row) {
        // The reference leaves declared-but-absent frames at rest offsets.
      } else if (channels == 3) {
        if (j == 0)
          std::copy(row, row + 3, p.begin());
        std::copy(row + 3 + j * 3, row + 6 + j * 3, angles.begin());
      } else if (channels == 6) {
        std::copy(row + j * 6, row + j * 6 + 3, p.begin());
        std::copy(row + j * 6 + 3, row + j * 6 + 6, angles.begin());
      } else if (j == 0)
        std::copy(row, row + 3, p.begin());
      else {
        auto d = row + 3 + (j - 1) * 9;
        for (int k = 0; k < 3; ++k) {
          p[k] += d[k] * d[k + 6];
          angles[k] = d[k + 3];
        }
      }
      local[f * joints + j] = product(axis_angle(order[0], angles[0]),
                                      product(axis_angle(order[1], angles[1]),
                                              axis_angle(order[2], angles[2])));
    }
  for (size_t f = 1; f < frames; ++f)
    for (size_t j = 0; j < joints; ++j) {
      auto &q = local[f * joints + j];
      auto previous = local[(f - 1) * joints + j];
      double a = -0., b = -0.;
      for (int k = 0; k < 4; ++k) {
        a += previous[k] * q[k];
        b += previous[k] * (-q[k]);
      }
      double flip = a < b ? 1. : 0.;
      for (auto &v : q)
        v = flip * (-v) + (1. - flip) * v;
    }
  const double matrix[9] = {1, 0, 0, 0, 0, -1, 0, 1, 0};
  Q change = matrix_quaternion_wxyz(matrix);
  std::vector<Q> changed(global.size());
  std::vector<V> converted(world.size());
  for (size_t f = 0; f < frames; ++f)
    for (size_t j = 0; j < joints; ++j) {
      auto n = f * joints + j;
      if (j == 0) {
        global[n] = local[n];
        world[n] = pos[n];
      } else {
        auto parent_index =
            out.parents[j] < 0 ? int64_t(j) + out.parents[j] : out.parents[j];
        if (parent_index < 0 || parent_index >= int64_t(j))
          throw Error("IndexError", "BVH parent does not precede the child");
        auto parent = f * joints + parent_index;
        global[n] = product(global[parent], local[n]);
        world[n] = rotate(global[parent], pos[n]);
        for (int k = 0; k < 3; ++k)
          world[n][k] += world[parent][k];
      }
      changed[n] = product(change, global[n]);
      // NumPy's vector/matrix path performs each three-term dot in order.
      for (int k = 0; k < 3; ++k)
        converted[n][k] =
            ((world[n][0] * matrix[k * 3] + world[n][1] * matrix[k * 3 + 1]) +
             world[n][2] * matrix[k * 3 + 2]) /
            100.;
    }
  out.arrays = {{"offsets", array(offsets, "<f8", {joints, 3})},
                {"parents", array(out.parents, "<i8", {joints})},
                {"quats", array(local, "<f8", {frames, joints, 4})},
                {"pos", array(pos, "<f8", {frames, joints, 3})},
                {"global_pos", array(converted, "<f8", {frames, joints, 3})},
                {"global_quat", array(changed, "<f8", {frames, joints, 4})}};
  return out;
}
} // namespace umr

namespace umr {
namespace {
Q normalized(Q q) {
  double norm =
      std::sqrt(((q[1] * q[1] + q[2] * q[2]) + q[3] * q[3]) + q[0] * q[0]);
  if (norm == 0 || std::isnan(norm))
    throw Error("ValueError", "Found zero norm quaternions in quat.");
  for (auto &v : q)
    v /= norm;
  return q;
}
Q compose_rotation(const Q &a, const Q &b) {
  return normalized({a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                     a[0] * b[1] + b[0] * a[1] + (a[2] * b[3] - a[3] * b[2]),
                     a[0] * b[2] + b[0] * a[2] + (a[3] * b[1] - a[1] * b[3]),
                     a[0] * b[3] + b[0] * a[3] + (a[1] * b[2] - a[2] * b[1])});
}
Q rotation(char axis, double radians) {
  double s = std::sin(radians / 2.);
  Q out{std::cos(radians / 2.), 0, 0, 0};
  out[axis == 'x' ? 1 : axis == 'y' ? 2 : 3] = s;
  return out;
}
V rotation_vector(Q q) {
  if (q[0] < 0 ||
      (q[0] == 0 &&
       (q[1] < 0 || (q[1] == 0 && (q[2] < 0 || (q[2] == 0 && q[3] < 0))))))
    for (auto &v : q)
      v = -v;
  double angle =
      2 *
      std::atan2(std::sqrt((q[1] * q[1] + q[2] * q[2]) + q[3] * q[3]), q[0]);
  double scale;
  if (angle <= 1e-3)
    scale =
        2 + (angle * angle) / 12 + 7 * (angle * angle) * (angle * angle) / 2880;
  else
    scale = angle / std::sin(angle / 2);
  return {scale * q[1], scale * q[2], scale * q[3]};
}
Q offset(const std::string &name) {
  const double pi = std::numbers::pi;
  if (name == "world")
    return rotation('x', 0);
  if (name == "Hips" || name == "Spine" || name == "Spine1" ||
      name == "Spine2" || name == "Neck" || name == "Head")
    return compose_rotation(rotation('z', -pi / 2), rotation('y', -pi / 2));
  if (name == "LeftUpLeg" || name == "LeftLeg" || name == "RightUpLeg" ||
      name == "RightLeg")
    return compose_rotation(rotation('z', pi / 2), rotation('y', pi / 2));
  if (name == "LeftFoot" || name == "RightFoot")
    return compose_rotation(rotation('z', 0.37117860986509),
                            rotation('y', pi / 2));
  if (name == "LeftToe" || name == "RightToe")
    return rotation('y', pi / 2);
  if (name == "LeftShoulder" || name == "LeftArm" || name == "LeftForeArm" ||
      name == "LeftHand")
    return rotation('x', pi / 2);
  if (name == "RightShoulder" || name == "RightArm" || name == "RightForeArm" ||
      name == "RightHand")
    return compose_rotation(rotation('z', pi), rotation('x', -pi / 2));
  throw Error("KeyError", "Unknown LAFAN bone: " + name);
}
} // namespace
Array lafan_smpl_pose(const LafanMotion &motion) {
  static const char *map[] = {
      "Hips",     "LeftUpLeg", "RightUpLeg", "Spine",        "LeftLeg",
      "RightLeg", "Spine1",    "LeftFoot",   "RightFoot",    "Spine2",
      "LeftToe",  "RightToe",  "Neck",       "LeftShoulder", "RightShoulder",
      "Head",     "LeftArm",   "RightArm",   "LeftForeArm",  "RightForeArm",
      "LeftHand", "RightHand"};
  const Array *orientations = nullptr;
  for (auto &[key, a] : motion.arrays)
    if (key == "global_quat")
      orientations = &a;
  if (!orientations)
    throw Error("KeyError", "global_quat");
  auto *raw = reinterpret_cast<const double *>(orientations->data);
  std::vector<V> poses(motion.frames * 22);
  for (size_t f = 0; f < motion.frames; ++f) {
    auto global = [&](size_t j) {
      auto p = raw + (f * motion.names.size() + j) * 4;
      return compose_rotation(normalized({p[0], p[1], p[2], p[3]}),
                              offset(motion.names[j]));
    };
    for (int j = 0; j < 22; ++j) {
      auto found = std::find(motion.names.begin(), motion.names.end(), map[j]);
      if (found == motion.names.end())
        throw Error("KeyError", map[j]);
      size_t index = found - motion.names.begin();
      Q q = global(index);
      if (j) {
        auto parent_index = motion.parents[index];
        if (parent_index < 0)
          parent_index += motion.names.size();
        auto parent = global(parent_index);
        for (int k = 1; k < 4; ++k)
          parent[k] = -parent[k];
        q = compose_rotation(parent, q);
      }
      poses[f * 22 + j] = rotation_vector(q);
    }
  }
  return array(poses, "<f8", {motion.frames, 22, 3});
}
} // namespace umr
