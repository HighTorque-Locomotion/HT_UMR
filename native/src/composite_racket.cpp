#include "umr/composite_racket.hpp"
#include "umr/numerics.hpp"
#include "umr/smplx.hpp"
#include "umr/source_surface.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
namespace umr {
namespace {
const Array &field(const Cache &c, const char *k) {
  for (auto &[name, v] : c)
    if (name == k)
      return v;
  throw Error("KeyError", k);
}
std::string up_axis(const Cache &c, const std::string &fallback) {
  for (auto &[name, v] : c)
    if (name == "coordinate_up")
      return unicode_scalar_text(v);
  return fallback;
}
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}
std::vector<Float3> points(const Array &a) {
  auto t = array_tensor(a).to(at::kFloat).contiguous();
  if (t.dim() != 2 || t.size(1) != 3)
    throw Error("ValueError", "Composite points must have shape (N,3)");
  std::vector<Float3> v(t.size(0));
  std::memcpy(v.data(), t.data_ptr<float>(), v.size() * sizeof(Float3));
  return v;
}
std::vector<Face> faces(const Array &a) {
  auto t = array_tensor(a).to(at::kInt).contiguous();
  if (t.dim() != 2 || t.size(1) != 3)
    throw Error("ValueError", "Composite faces must have shape (N,3)");
  std::vector<Face> v(t.size(0));
  std::memcpy(v.data(), t.data_ptr<int>(), v.size() * sizeof(Face));
  return v;
}
Vec3 normalize(Vec3 v) {
  double n = std::max(row_norm3(v.data()), 1e-12);
  for (auto &x : v)
    x /= n;
  return v;
}
Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
Vec3 transform(const Float3 &p, const float *t, bool y) {
  Vec3 v;
  for (int row = 0; row < 3; ++row) {
    double sum = 0.;
    for (int k = 0; k < 3; ++k)
      sum += double(t[row * 4 + k]) * double(p[k]);
    v[row] = sum + double(t[row * 4 + 3]);
  }
  return y ? Vec3{v[0], -v[2], v[1]} : v;
}
template <class T>
Array array(const std::vector<T> &v, const char *dtype,
            std::vector<size_t> shape) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return make_array(dtype, std::move(shape), false, std::move(b));
}
} // namespace
CompositeRacket bind_composite_racket(
    const std::vector<Float3> &slots, const std::vector<Float3> &body_vertices,
    const std::vector<Face> &body_faces, std::vector<Float3> &source,
    std::vector<Float3> &normals, std::vector<int> &parts,
    std::vector<Float3> &tpose_normals, const std::vector<int32_t> &frames,
    const std::string &up, double ground, double scale,
    const std::filesystem::path &source_tpose,
    const std::filesystem::path &tpose, const std::filesystem::path &trajectory,
    int nearest_k, int racket_part) {
  auto pose = load_cache(tpose), body = load_cache(source_tpose),
       motion = load_cache(trajectory);
  auto world = points(field(pose, "vertices_world")),
       local = points(field(pose, "vertices_local_m")),
       joints = points(field(body, "joints_world"));
  auto face = faces(field(pose, "faces"));
  if (lower(up_axis(pose, up)) != lower(up) ||
      lower(up_axis(motion, up)) != lower(up))
    throw Error("ValueError", "Composite racket up-axis mismatch");
  if (world.size() != local.size())
    throw Error("ValueError", "Racket T-pose local/world vertex counts differ");
  if (joints.size() <= 3)
    throw Error("IndexError", "Source T-pose has no spine1 joint");
  auto centered = world;
  for (auto &v : centered)
    for (int k = 0; k < 3; ++k)
      v[k] -= joints[3][k];
  auto combined = body_vertices;
  combined.insert(combined.end(), centered.begin(), centered.end());
  auto combined_faces = body_faces;
  for (auto f : face) {
    for (auto &i : f)
      i += body_vertices.size();
    combined_faces.push_back(f);
  }
  auto binding =
      bind_points_to_mesh(slots, combined, combined_faces, nearest_k);
  CompositeRacket state;
  state.source_tpose = source_tpose;
  state.tpose = tpose;
  state.trajectory = trajectory;
  std::vector<Float3> selected;
  for (size_t i = 0; i < binding.face_ids.size(); ++i)
    if (size_t(binding.face_ids[i]) >= body_faces.size()) {
      state.slot_ids.push_back(i);
      selected.push_back(slots[i]);
    }
  if (selected.empty())
    throw Error("ValueError",
                "No learned source slots were classified as racket surface");
  auto rb = bind_points_to_mesh(selected, centered, face, nearest_k);
  state.face_ids.assign(rb.face_ids.begin(), rb.face_ids.end());
  state.bary = rb.bary;
  auto transforms = array_tensor(field(motion, "mesh_world_transforms"))
                        .to(at::kFloat)
                        .contiguous();
  if (transforms.dim() != 3 || transforms.size(1) != 4 ||
      transforms.size(2) != 4)
    throw Error("ValueError", "Racket transforms must have shape (F,4,4)");
  int64_t offset = 0;
  for (auto &[k, v] : motion)
    if (k == "frame_offset")
      offset = array_tensor(v).item<int64_t>();
  if (frames.size() && transforms.size(0) == 0)
    throw Error("IndexError", "Empty racket trajectory");
  bool y = lower(up) == "y";
  size_t count = selected.size(), width = slots.size();
  if (source.size() != frames.size() * width ||
      normals.size() != source.size() || parts.size() != width ||
      tpose_normals.size() != width)
    throw Error("ValueError", "Composite source shape mismatch");
  std::vector<Float3> local_points(count), triangles(count * 3);
  for (size_t i = 0; i < count; ++i) {
    auto f = face.at(rb.face_ids[i]);
    for (int v = 0; v < 3; ++v) {
      triangles[i * 3 + v] = local.at(f[v]);
      state.template_triangles.push_back(world.at(f[v]));
    }
    for (int k = 0; k < 3; ++k) {
      float sum = 0.f;
      for (int v = 0; v < 3; ++v)
        sum += rb.bary[i][v] * triangles[i * 3 + v][k];
      local_points[i][k] = sum;
    }
    auto n = normalize({rb.normals[i][0], rb.normals[i][1], rb.normals[i][2]});
    for (int k = 0; k < 3; ++k)
      tpose_normals.at(state.slot_ids[i])[k] = float(n[k]);
    parts.at(state.slot_ids[i]) = racket_part;
  }
  state.motion_triangles.resize(frames.size() * count * 3);
  for (size_t f = 0; f < frames.size(); ++f) {
    int64_t index = std::clamp<int64_t>(int64_t(frames[f]) - offset, 0,
                                        transforms.size(0) - 1);
    state.frame_ids.push_back(index);
    auto t = transforms.data_ptr<float>() + index * 16;
    for (size_t i = 0; i < count; ++i) {
      auto p = transform(local_points[i], t, y);
      p[2] -= ground;
      for (int k = 0; k < 3; ++k)
        source[f * width + state.slot_ids[i]][k] = float(p[k] * scale);
      Vec3 tri[3];
      for (int v = 0; v < 3; ++v) {
        tri[v] = transform(triangles[i * 3 + v], t, y);
        for (int k = 0; k < 3; ++k)
          state.motion_triangles[(f * count + i) * 3 + v][k] = float(tri[v][k]);
      }
      Vec3 a, b;
      for (int k = 0; k < 3; ++k) {
        a[k] = tri[1][k] - tri[0][k];
        b[k] = tri[2][k] - tri[0][k];
      }
      auto n = normalize(cross(a, b));
      for (int k = 0; k < 3; ++k)
        normals[f * width + state.slot_ids[i]][k] = float(n[k]);
    }
  }
  return state;
}
void transport_composite_normals(std::vector<Float3> &targets,
                                 const std::vector<Float3> &robot_normals,
                                 const CompositeRacket &state) {
  size_t count = state.slot_ids.size(), width = robot_normals.size();
  if (targets.size() != state.frame_ids.size() * width)
    throw Error("ValueError", "Composite normal target shape mismatch");
  std::vector<Face> face;
  std::vector<int> ids;
  std::vector<Float3> selected;
  for (size_t i = 0; i < count; ++i) {
    face.push_back({int(i * 3), int(i * 3 + 1), int(i * 3 + 2)});
    ids.push_back(i);
    selected.push_back(robot_normals.at(state.slot_ids[i]));
  }
  for (size_t f = 0; f < state.frame_ids.size(); ++f) {
    std::vector<Float3> v(state.motion_triangles.begin() + f * count * 3,
                          state.motion_triangles.begin() + (f + 1) * count * 3);
    auto n =
        source_normal_targets(v, state.template_triangles, face, ids, selected);
    for (size_t i = 0; i < count; ++i)
      targets[f * width + state.slot_ids[i]] = n[i];
  }
}
ObjectSource composite_racket_contacts(const std::vector<Float3> &source,
                                       size_t width,
                                       const std::vector<int32_t> &racket_slots,
                                       const CompositeRacket &state,
                                       double snap) {
  if (racket_slots.empty())
    throw Error("ValueError",
                "Composite racket contact map has no target racket slots");
  if (!width || source.size() % width)
    throw Error("ValueError", "Invalid composite contact shape");
  size_t frames = source.size() / width;
  std::vector<float> distances(frames * width);
  std::vector<int32_t> ids(frames * width);
  std::vector<Float3> vectors(frames * width), world;
  for (size_t f = 0; f < frames; ++f) {
    std::vector<Vec3> points, query;
    for (int id : racket_slots) {
      auto &p = source.at(f * width + id);
      points.push_back({p[0], p[1], p[2]});
      world.push_back(p);
    }
    for (size_t i = 0; i < width; ++i) {
      auto &p = source[f * width + i];
      query.push_back({p[0], p[1], p[2]});
    }
    auto nearest = KDTree(points).query(query, 1);
    for (size_t i = 0; i < width; ++i) {
      auto id = nearest[i];
      if (id < 0 || size_t(id) >= racket_slots.size())
        throw Error("IndexError", "Invalid racket nearest-neighbor index");
      Vec3 d;
      for (int k = 0; k < 3; ++k)
        d[k] = query[i][k] - points[id][k];
      double distance = row_norm3(d.data());
      bool zero = snap > 0 && distance < snap;
      distances[f * width + i] = zero ? 0.f : float(distance);
      ids[f * width + i] = racket_slots[id];
      for (int k = 0; k < 3; ++k)
        vectors[f * width + i][k] =
            zero ? 0.f
                 : source[f * width + i][k] -
                       world[f * racket_slots.size() + id][k];
    }
    for (int id : state.slot_ids) {
      distances.at(f * width + id) = std::numeric_limits<float>::infinity();
      ids.at(f * width + id) = -1;
      vectors.at(f * width + id) = {0, 0, 0};
    }
  }
  // The reference summary reduction raises on an all-racket source (no finite
  // values).
  if (std::none_of(distances.begin(), distances.end(),
                   [](float x) { return std::isfinite(x); }))
    throw Error(
        "ValueError",
        "zero-size array to reduction operation minimum which has no identity");
  ObjectSource out;
  out.metadata = Value::object();
  for (auto &[k, v] : std::vector<std::pair<std::string, std::string>>{
           {"mode", "robot_slot_object"},
           {"name", "federer_racket_slots"},
           {"path", state.tpose.string()},
           {"prop_path", state.trajectory.string()},
           {"retarget_object_size", "correspondence_slots"}})
    out.metadata.set(k, Value::string(v));
  out.metadata.set("source_mesh_scale", Value::floating(1.));
  out.metadata.set("retarget_mesh_scale", Value::floating(1.));
  out.arrays = {
      {"source_points_local", tensor_array(at::zeros({0, 3}, at::kFloat))},
      {"source_points_world",
       array(world, "<f4", {frames, racket_slots.size(), 3})},
      {"retarget_points_local", tensor_array(at::zeros({0, 3}, at::kFloat))},
      {"retarget_points_world",
       tensor_array(at::zeros({int64_t(frames), 0, 3}, at::kFloat))},
      {"distances", array(distances, "<f4", {frames, width})},
      {"object_ids", array(ids, "<i4", {frames, width})},
      {"pair_vectors", array(vectors, "<f4", {frames, width, 3})},
      {"motion_positions",
       tensor_array(at::zeros({int64_t(frames), 3}, at::kFloat))},
      {"motion_quats_wxyz",
       tensor_array(at::zeros({int64_t(frames), 4}, at::kFloat))},
      {"racket_slot_ids", array(racket_slots, "<i4", {racket_slots.size()})}};
  return out;
}
} // namespace umr
