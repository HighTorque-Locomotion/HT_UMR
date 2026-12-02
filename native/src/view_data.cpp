#include "umr/view_data.hpp"
#include "umr/smplx.hpp"
#include <ATen/TensorIndexing.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
namespace umr {
namespace {
using at::indexing::Slice;
using Fields = std::map<std::string, Array>;
double number(const Value &v, const std::string &k, double fallback) {
  auto p = v.find(k);
  if (!p)
    return fallback;
  if (p->kind == Value::Kind::Float)
    return p->real;
  if (p->kind == Value::Kind::Bool)
    return p->boolean;
  return std::stod(p->text);
}
bool enabled(const Value &v, const char *k) {
  auto p = v.find(k);
  return p && p->truth();
}
std::string text(const Value &v, const std::string &k, std::string fallback) {
  auto p = v.find(k);
  return p ? p->text : fallback;
}
at::Tensor get(const Fields &f, const std::string &k, at::ScalarType type) {
  return array_tensor(f.at(k)).to(type).contiguous();
}
at::Tensor offset(const Value &o) {
  auto t = at::zeros({3}, at::kDouble);
  if (auto p = o.find("source_slot_offset")) {
    for (size_t i = 0; i < std::min(size_t(3), p->items.size()); ++i) {
      auto &v = p->items[i];
      t.data_ptr<double>()[i] =
          v.kind == Value::Kind::Float ? v.real : std::stod(v.text);
    }
  }
  return t;
}
void put(Cache &out, const std::string &k, const at::Tensor &t) {
  out.emplace_back(k, tensor_array(t));
}
void scalar(Cache &out, const std::string &k, double v) {
  put(out, k, at::scalar_tensor(v, at::kDouble));
}
void integer(Cache &out, const std::string &k, int64_t v) {
  put(out, k, at::scalar_tensor(v, at::kLong));
}
at::Tensor selected(const Fields &f, const std::string &mode, int64_t count,
                    const Value &o, const std::string &prefix) {
  auto ids = mode == "selected" && f.contains("surface_vector_slot_ids")
                 ? get(f, "surface_vector_slot_ids", at::kInt).reshape({-1})
                 : at::arange(count, at::kInt);
  ids = ids.index({(ids >= 0) & (ids < count)});
  int64_t stride = std::max(int64_t(1),
                            int64_t(number(o, prefix + "_slot_stride", 1))),
          limit = number(o, prefix + "_slot_max", 0);
  ids = ids.slice(0, 0, ids.numel(), stride);
  if (limit > 0)
    ids = ids.slice(0, 0, limit);
  return ids.contiguous();
}
std::set<int> group(const Fields &f, const char *key) {
  std::set<int> out;
  if (f.contains(key)) {
    auto t = get(f, key, at::kInt).reshape({-1});
    out.insert(t.data_ptr<int>(), t.data_ptr<int>() + t.numel());
  }
  return out;
}
} // namespace
Cache prepare_view_overlays(const Cache &result, const Value &options,
                            const Array &playback_frame_ids) {
  Fields f(result.begin(), result.end());
  Cache out;
  auto frames = array_tensor(playback_frame_ids).to(at::kLong).reshape({-1});
  if (enabled(options, "show_source_slots") && f.contains("source_points")) {
    auto points = get(f, "source_points", at::kFloat);
    if (points.dim() != 3 || points.size(-1) != 3)
      throw Error("ValueError", "source_points must have shape (T, N, 3)");
    if (points.size(0) > 0) {
      if (frames.numel() && frames.max().item<int64_t>() >= points.size(0))
        throw Error("ValueError",
                    "source_points has fewer frames than the selected maximum");
      auto ids = selected(f, text(options, "source_slot_mode", "all"),
                          points.size(1), options, "source");
      if (ids.numel()) {
        auto colors = at::empty({ids.numel(), 4}, at::kFloat);
        auto *p = colors.data_ptr<float>();
        for (int64_t i = 0; i < ids.numel(); ++i) {
          p[i * 4] = .10;
          p[i * 4 + 1] = .55;
          p[i * 4 + 2] = 1.;
          p[i * 4 + 3] = number(options, "source_slot_alpha", .9);
        }
        put(out, "source.points", points.index({frames}));
        put(out, "source.slot_ids", ids);
        put(out, "source.colors", colors);
        scalar(out, "source.radius",
               number(options, "source_slot_radius", .004));
        put(out, "source.offset", offset(options));
        put(out, "source.full_nr_slots", at::scalar_tensor(false, at::kBool));
        put(out, "source.result_frame_ids", frames.to(at::kInt));
      }
    }
  }
  if (enabled(options, "show_robot_slots") &&
      f.contains("robot_contact_geom_ids") &&
      f.contains("robot_contact_local_pos")) {
    auto mode = text(options, "robot_slot_mode", "all");
    bool all = mode == "all" && f.contains("robot_all_contact_geom_ids") &&
               f.contains("robot_all_contact_local_pos");
    auto geom =
        get(f, all ? "robot_all_contact_geom_ids" : "robot_contact_geom_ids",
            at::kInt)
            .reshape({-1});
    auto local =
        get(f, all ? "robot_all_contact_local_pos" : "robot_contact_local_pos",
            at::kFloat);
    if (local.dim() != 2 || local.size(-1) != 3)
      throw Error("ValueError",
                  "robot_contact_local_pos must have shape (N, 3)");
    if (geom.numel() != local.size(0))
      throw Error("ValueError", "robot slot binding mismatch");
    auto ids = selected(f, mode, local.size(0), options, "robot");
    if (ids.numel()) {
      auto rest = group(f, "surface_vector_rest_slot_ids"),
           hand = group(f, "surface_vector_hand_slot_ids"),
           foot = group(f, "surface_vector_foot_slot_ids");
      auto colors = at::empty({ids.numel(), 4}, at::kFloat);
      auto *p = colors.data_ptr<float>();
      for (int64_t i = 0; i < ids.numel(); ++i) {
        int id = ids.data_ptr<int>()[i];
        double r = .78, g = .78, b = .78;
        if (hand.contains(id)) {
          r = 1.;
          g = .62;
          b = .18;
        } else if (foot.contains(id)) {
          r = .20;
          g = 1.;
          b = .55;
        } else if (rest.contains(id)) {
          r = .22;
          g = .62;
          b = 1.;
        }
        p[i * 4] = r;
        p[i * 4 + 1] = g;
        p[i * 4 + 2] = b;
        p[i * 4 + 3] = number(options, "robot_slot_alpha", .45);
      }
      put(out, "robot.geom_ids", geom);
      put(out, "robot.local_pos", local);
      put(out, "robot.slot_ids", ids);
      put(out, "robot.colors", colors);
      scalar(out, "robot.radius", number(options, "robot_slot_radius", .004));
    }
  }
  if (enabled(options, "show_ground_contact_map") &&
      f.contains("source_ground_contact_distances") &&
      f.contains("robot_contact_geom_ids") &&
      f.contains("robot_contact_local_pos")) {
    auto distances = get(f, "source_ground_contact_distances", at::kFloat);
    if (distances.dim() != 2)
      throw Error("ValueError",
                  "source_ground_contact_distances must have shape (T, N)");
    if (distances.numel()) {
      if (frames.numel() && frames.max().item<int64_t>() >= distances.size(0))
        throw Error("ValueError", "source_ground_contact_distances has fewer "
                                  "frames than the selected maximum");
      auto geom = get(f, "robot_contact_geom_ids", at::kInt).reshape({-1}),
           local = get(f, "robot_contact_local_pos", at::kFloat);
      if (geom.numel() != distances.size(1) ||
          local.size(0) != distances.size(1))
        throw Error("ValueError", "Ground-contact slot count mismatch");
      auto ids =
          selected(f, "selected", distances.size(1), Value::object(), "");
      if (ids.numel()) {
        auto rank =
            f.contains("source_ground_contact_weight_distances")
                ? get(f, "source_ground_contact_weight_distances", at::kFloat)
                : distances;
        if (rank.sizes() != distances.sizes())
          rank = distances;
        double threshold =
            number(options, "ground_contact_map_threshold", .075);
        if (threshold < 0)
          threshold = f.contains("ground_contact_map_threshold")
                          ? get(f, "ground_contact_map_threshold", at::kDouble)
                                .reshape({-1})[0]
                                .item<double>()
                          : .075;
        int64_t maximum = number(options, "ground_contact_map_max_points", -1);
        if (maximum < 0)
          maximum = f.contains("ground_contact_map_max_points")
                        ? get(f, "ground_contact_map_max_points", at::kLong)
                              .reshape({-1})[0]
                              .item<int64_t>()
                        : 64;
        auto take = ids.to(at::kLong);
        auto d = distances.index({frames}).index({Slice(), take}),
             r = rank.index({frames}).index({Slice(), take});
        int64_t capacity = (d <= threshold).sum(1).max().item<int64_t>();
        if (maximum != 0)
          capacity = std::min(capacity, std::max(int64_t(0), maximum));
        put(out, "ground.distances", d);
        put(out, "ground.rank_distances", r);
        put(out, "ground.geom_ids", geom.index({take}));
        put(out, "ground.local_pos", local.index({take}));
        scalar(out, "ground.threshold", threshold);
        integer(out, "ground.max_points", maximum);
        scalar(out, "ground.radius",
               number(options, "ground_contact_map_radius", .008));
        scalar(out, "ground.alpha",
               number(options, "ground_contact_map_alpha", 1.));
        integer(out, "ground.capacity", capacity);
      }
    }
  }
  return out;
}
Cache prepare_view_camera(const Array &qpos, const Value &options) {
  auto q = array_tensor(qpos).to(at::kDouble).contiguous();
  if (q.dim() != 2 || q.size(0) == 0 || q.size(1) < 3)
    throw Error("ValueError", "Invalid playback qpos");
  auto mode = text(options, "camera_mode", "root");
  bool midpoint =
      mode == "fixed-robot-smpl-midpoint" || mode == "robot-smpl-midpoint";
  auto shift = offset(options);
  shift.data_ptr<double>()[2] = 0.;
  auto look = q[0].slice(0, 0, 3).clone();
  double distance = number(options, "camera_distance", 2.2);
  if (midpoint) {
    auto *p = q.data_ptr<double>();
    double lo[3], hi[3];
    for (int j = 0; j < 3; ++j) {
      double sum = 0.;
      lo[j] = hi[j] = p[j];
      for (int64_t i = 0; i < q.size(0); ++i) {
        double v = p[i * q.size(1) + j];
        sum += v;
        lo[j] = std::isnan(v) ? v : std::min(lo[j], v);
        hi[j] = std::isnan(v) ? v : std::max(hi[j], v);
      }
      look.data_ptr<double>()[j] =
          sum / double(q.size(0)) + .5 * shift.data_ptr<double>()[j];
      lo[j] = std::min(lo[j], lo[j] + shift.data_ptr<double>()[j]);
      hi[j] = std::max(hi[j], hi[j] + shift.data_ptr<double>()[j]);
    }
    look.data_ptr<double>()[2] = 0.;
    double radius = 0.;
    for (int i = 0; i < 8; ++i) {
      double sum = 0.;
      for (int j = 0; j < 3; ++j) {
        double d =
            ((i >> (2 - j)) & 1 ? hi[j] : lo[j]) - look.data_ptr<double>()[j];
        sum += d * d;
      }
      radius = std::max(radius, std::sqrt(sum));
    }
    distance = std::max(distance, radius * 2.2);
  }
  Cache out;
  put(out, "camera.lookat", look);
  scalar(out, "camera.distance", distance);
  return out;
}
} // namespace umr
namespace umr {
void update_view_camera(ViewCameraState &state, const Value &options,
                        const std::array<double, 3> &robot,
                        const std::array<double, 3> &fixed, double distance,
                        int64_t cursor, bool smooth_state, bool update_lookat) {
  if (!update_lookat)
    return;
  auto mode = text(options, "camera_mode", "root");
  std::array<double, 3> point;
  bool valid = true;
  if (mode == "fixed-robot-smpl-midpoint")
    point = fixed;
  else if (mode == "robot-smpl-midpoint") {
    auto shift = offset(options);
    for (int j = 0; j < 3; ++j)
      point[j] = robot[j] + .5 * shift.data_ptr<double>()[j];
    point[2] = 0.;
  } else {
    auto follow = options.find("follow_root");
    valid = !follow || follow->truth();
    point = robot;
  }
  if (valid) {
    double smooth = std::clamp(number(options, "camera_smooth", .85), 0., .999);
    if (smooth_state && smooth > 0.) {
      if (!state.has_smoothed || cursor == 0)
        state.smoothed = point;
      else
        for (int j = 0; j < 3; ++j)
          state.smoothed[j] =
              smooth * state.smoothed[j] + (1. - smooth) * point[j];
      state.has_smoothed = true;
      state.lookat = state.smoothed;
    } else
      state.lookat = point;
  }
  auto lock = options.find("lock_camera");
  if ((!lock || lock->truth()) && mode != "root") {
    state.distance = distance;
    state.azimuth = number(options, "camera_azimuth", -135.);
    state.elevation = number(options, "camera_elevation", -18.);
  }
}
at::Tensor view_ground_colors(const at::Tensor &distances, double threshold,
                              double alpha) {
  auto d = distances.to(at::kFloat).reshape({-1});
  threshold = std::max(threshold, 1e-8);
  auto t = (d / threshold).clamp(0., 1.).unsqueeze(1);
  auto near = at::tensor({1.f, .04f, .02f}),
       far = at::tensor({1.f, .92f, .05f});
  auto rgb = near.unsqueeze(0) * (1. - t) + far.unsqueeze(0) * t;
  auto rgba = at::empty({d.numel(), 4}, at::kFloat);
  rgba.slice(1, 0, 3).copy_(rgb);
  rgba.select(1, 3).fill_(alpha);
  return rgba;
}
} // namespace umr
