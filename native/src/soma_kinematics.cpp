#include "umr/soma_kinematics.hpp"
#include "umr/numerics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
namespace umr {
namespace {
const Array &field(const SomaRaw &s, const char *k) {
  for (auto &[name, a] : s.arrays)
    if (name == k)
      return a;
  throw Error("KeyError", k);
}
std::array<double, 9> axis_rotation(char axis, double angle) {
  double v = angle * (std::numbers::pi / 180.);
  double x = 0, y = 0, z = 0, w = std::cos(v / 2.), s = std::sin(v / 2.);
  if (axis == 'x')
    x = s;
  else if (axis == 'y')
    y = s;
  else if (axis == 'z')
    z = s;
  else
    throw Error("ValueError", "Invalid rotation axis");
  double x2 = x * x, y2 = y * y, z2 = z * z, w2 = w * w, xy = x * y, zw = z * w,
         xz = x * z, yw = y * w, yz = y * z, xw = x * w;
  return {x2 - y2 - z2 + w2, 2 * (xy - zw),      2 * (xz + yw),
          2 * (xy + zw),     -x2 + y2 - z2 + w2, 2 * (yz - xw),
          2 * (xz - yw),     2 * (yz + xw),      -x2 - y2 + z2 + w2};
}
bool finger(const std::string &name) {
  return name != "LeftHand" && name != "RightHand" &&
         (name.starts_with("LeftHand") || name.starts_with("RightHand") ||
          name.starts_with("leftHand") || name.starts_with("rightHand"));
}
} // namespace
std::array<double, 9> soma_axis_rotation(char axis, double angle) {
  return axis_rotation(axis, angle);
}
Array soma_global_transforms(const SomaRaw &s,
                             const std::vector<int32_t> &frames,
                             bool zero_fingers) {
  auto &values = field(s, "motion_values");
  auto &parent_array = field(s, "parents");
  auto &offset_array = field(s, "offsets");
  auto &channel_array = field(s, "channel_offsets");
  auto contiguous = [](const Array &a) {
    ptrdiff_t stride = a.itemsize;
    for (size_t i = a.shape.size(); i-- > 0;) {
      if (a.strides[i] != stride)
        return false;
      stride *= a.shape[i];
    }
    return true;
  };
  if (values.dtype != "<f4" || values.shape.size() != 2 ||
      parent_array.dtype != "<i4" || parent_array.shape.size() != 1 ||
      offset_array.dtype != "<f4" ||
      offset_array.shape != std::vector<size_t>{parent_array.shape[0], 3} ||
      channel_array.dtype != "<i4" ||
      channel_array.shape != parent_array.shape || !contiguous(values) ||
      !contiguous(parent_array) || !contiguous(offset_array) ||
      !contiguous(channel_array))
    throw Error("ValueError", "Invalid SOMA BVH array layout");
  auto *channel_metadata = s.metadata.find("channels");
  auto *name_metadata = s.metadata.find("joint_names");
  if (!channel_metadata || !name_metadata ||
      channel_metadata->items.size() != parent_array.shape[0] ||
      name_metadata->items.size() != parent_array.shape[0])
    throw Error("ValueError", "SOMA BVH channel/name count mismatch");
  auto parents = reinterpret_cast<const int32_t *>(parent_array.data);
  auto offsets = reinterpret_cast<const float *>(offset_array.data);
  auto starts = reinterpret_cast<const int32_t *>(channel_array.data);
  auto data = reinterpret_cast<const float *>(values.data);
  size_t joints = parent_array.shape.at(0), width = values.shape.at(1);
  auto &channels = s.metadata.find("channels")->items;
  auto &names = s.metadata.find("joint_names")->items;
  std::vector<double> world(frames.size() * joints * 16, 0.);
  for (size_t j = 0; j < joints; ++j) {
    if (starts[j] < 0 ||
        size_t(starts[j]) + channels.at(j).items.size() > width)
      throw Error("IndexError", "BVH channel range out of bounds");
    bool haspos = false;
    for (auto &ch : channels.at(j).items) {
      auto name = ch.text;
      std::transform(name.begin(), name.end(), name.begin(),
                     [](unsigned char c) { return std::tolower(c); });
      haspos |= name.find("position") != std::string::npos;
    }
    bool zero = zero_fingers && finger(names.at(j).text);
    for (size_t fi = 0; fi < frames.size(); ++fi) {
      int64_t frame = frames[fi];
      if (frame < 0)
        frame += values.shape[0];
      if (frame < 0 || frame >= int64_t(values.shape[0]))
        throw Error("IndexError", "BVH frame index out of bounds");
      std::array<double, 3> pos =
          haspos ? std::array<double, 3>{0, 0, 0}
                 : std::array<double, 3>{offsets[j * 3], offsets[j * 3 + 1],
                                         offsets[j * 3 + 2]};
      std::array<double, 9> rot = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      for (size_t k = 0; k < channels[j].items.size(); ++k) {
        auto name = channels[j].items[k].text;
        std::transform(name.begin(), name.end(), name.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        double value = data[frame * width + starts[j] + k];
        char axis = name.at(0);
        if (name.find("position") != std::string::npos) {
          int index = axis == 'x' ? 0 : axis == 'y' ? 1 : axis == 'z' ? 2 : -1;
          if (index < 0)
            throw Error("KeyError", "Invalid position axis");
          pos[index] = value * .01;
        } else if (name.find("rotation") != std::string::npos && !zero) {
          auto r = axis_rotation(axis, value);
          auto product =
              matmul({rot.data(), 3, 3, 3, 1}, {r.data(), 3, 3, 3, 1});
          std::copy(product.begin(), product.end(), rot.begin());
        }
      }
      std::array<double, 16> local{};
      local[15] = 1;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c)
          local[r * 4 + c] = rot[r * 3 + c];
        local[r * 4 + 3] = pos[r];
      }
      auto target = world.data() + (fi * joints + j) * 16;
      if (parents[j] < 0)
        std::copy(local.begin(), local.end(), target);
      else {
        if (parents[j] >= int(joints))
          throw Error("IndexError", "BVH parent index out of bounds");
        auto p =
            matmul({world.data() + (fi * joints + parents[j]) * 16, 4, 4, 4, 1},
                   {local.data(), 4, 4, 4, 1});
        std::copy(p.begin(), p.end(), target);
      }
    }
  }
  std::vector<std::byte> bytes(world.size() * 8);
  std::memcpy(bytes.data(), world.data(), bytes.size());
  return make_array("<f8", {frames.size(), joints, 4, 4}, false,
                    std::move(bytes));
}
Cache soma_bvh_pose(const SomaRaw &sequence, const std::vector<int32_t> &frames,
                    const std::vector<std::string> &public_names,
                    bool zero_fingers) {
  auto &values = field(sequence, "motion_values"),
       &starts = field(sequence, "channel_offsets");
  validate_array(values);
  validate_array(starts);
  if (values.dtype != "<f4" || values.shape.size() != 2 ||
      starts.dtype != "<i4" || starts.shape.size() != 1)
    throw Error("ValueError", "Invalid BVH pose arrays");
  auto channel_info = sequence.metadata.find("channels"),
       names_info = sequence.metadata.find("joint_names");
  if (!channel_info || !names_info ||
      channel_info->items.size() != starts.shape[0] ||
      names_info->items.size() != starts.shape[0] || public_names.empty())
    throw Error("ValueError", "Invalid BVH pose metadata");
  auto &channels = channel_info->items, &names = names_info->items;
  auto n = frames.size(), joints = public_names.size() - 1,
       width = values.shape[1];
  auto data = reinterpret_cast<const float *>(values.data);
  auto offsets = reinterpret_cast<const int32_t *>(starts.data);
  std::vector<float> poses(n * joints * 3, 0.f), translation(n * 3, 0.f);
  int64_t root = -1;
  for (auto candidate : {"Hips", "Root"}) {
    for (size_t j = 0; j < names.size(); ++j)
      if (names[j].text == candidate) {
        bool has = false;
        for (auto &c : channels[j].items) {
          auto name = c.text;
          std::transform(name.begin(), name.end(), name.begin(),
                         [](unsigned char c) { return std::tolower(c); });
          has |= name.find("position") != std::string::npos;
        }
        if (has) {
          root = j;
          break;
        }
      }
    if (root >= 0)
      break;
  }
  for (size_t j = 0; j < names.size(); ++j) {
    if (offsets[j] < 0 || size_t(offsets[j]) + channels[j].items.size() > width)
      throw Error("IndexError", "BVH channel range out of bounds");
    std::vector<std::pair<size_t, int>> rot, pos;
    for (size_t k = 0; k < channels[j].items.size(); ++k) {
      auto name = channels[j].items[k].text;
      std::transform(name.begin(), name.end(), name.begin(),
                     [](unsigned char c) { return std::tolower(c); });
      int axis = name.empty() ? -1
                              : (name[0] == 'x'   ? 0
                                 : name[0] == 'y' ? 1
                                 : name[0] == 'z' ? 2
                                                  : -1);
      if (name.find("rotation") != std::string::npos)
        rot.emplace_back(k, axis);
      if (name.find("position") != std::string::npos)
        pos.emplace_back(k, axis);
    }
    auto lookup =
        std::find(public_names.begin(), public_names.end(), names[j].text);
    int64_t public_id =
        lookup == public_names.end() ? -1 : lookup - public_names.begin();
    bool zero = zero_fingers && finger(names[j].text);
    if (!zero && !rot.empty()) {
      if (rot.size() > 3)
        throw Error("ValueError", "Expected up to three Euler axes");
      for (size_t k = 0; k < rot.size(); ++k)
        if (rot[k].second < 0 || (k && rot[k].second == rot[k - 1].second))
          throw Error("ValueError", "Invalid Euler rotation order");
    }
    for (size_t frame = 0; frame < n; ++frame) {
      int64_t fi = frames[frame];
      if (fi < 0)
        fi += values.shape[0];
      if (fi < 0 || fi >= int64_t(values.shape[0]))
        throw Error("IndexError", "BVH frame out of bounds");
      auto input = data + fi * width + offsets[j];
      if (int64_t(j) == root)
        for (auto [k, axis] : pos)
          if (axis >= 0)
            translation[frame * 3 + axis] = input[k] * .01f;
      if (zero || rot.empty())
        continue;
      std::array<double, 4> q{};
      bool first = true;
      for (auto [k, axis] : rot) {
        double angle = double(input[k]) * (std::numbers::pi / 180.);
        std::array<double, 4> r{};
        r[3] = std::cos(angle / 2);
        r[axis] = std::sin(angle / 2);
        if (first) {
          q = r;
          first = false;
        } else {
          auto p = q;
          std::array<double, 3> cross{p[1] * r[2] - p[2] * r[1],
                                      p[2] * r[0] - p[0] * r[2],
                                      p[0] * r[1] - p[1] * r[0]};
          for (int axis = 0; axis < 3; ++axis)
            q[axis] = p[3] * r[axis] + r[3] * p[axis] + cross[axis];
          q[3] = p[3] * r[3] - p[0] * r[0] - p[1] * r[1] - p[2] * r[2];
        }
      }
      if (q[3] < 0 || (q[3] == 0 && q[0] < 0) ||
          (q[3] == 0 && q[0] == 0 && q[1] < 0) ||
          (q[3] == 0 && q[0] == 0 && q[1] == 0 && q[2] < 0))
        for (auto &x : q)
          x *= -1.;
      double angle =
          2 *
          std::atan2(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]), q[3]);
      double scale;
      if (angle <= 1e-3) {
        double square = angle * angle;
        scale = 2 + square / 12 + 7 * square * square / 2880;
      } else
        scale = angle / std::sin(angle / 2);
      if (public_id > 0)
        for (int axis = 0; axis < 3; ++axis)
          poses[(frame * joints + public_id - 1) * 3 + axis] =
              float(scale * q[axis]);
    }
  }
  auto pack = [](const std::vector<float> &v, std::vector<size_t> shape) {
    std::vector<std::byte> bytes(v.size() * sizeof(float));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    return make_array("<f4", shape, false, std::move(bytes));
  };
  return {{"poses", pack(poses, {n, joints, 3})},
          {"translation", pack(translation, {n, 3})}};
}
} // namespace umr
