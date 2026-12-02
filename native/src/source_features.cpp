#include "umr/source_features.hpp"
#include "umr/chunk_store.hpp"
#include "umr/composite_racket.hpp"
#include "umr/nr_source.hpp"
#include "umr/profile.hpp"
#include "umr/soma_body.hpp"
#include "umr/soma_mhr_source.hpp"
#include "umr/value.hpp"
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
namespace umr {
namespace {
BodyOutput source_motion(BodyRuntime &runtime,
                         const std::filesystem::path &model,
                         const SmplMotion &motion,
                         const std::vector<int32_t> &frames,
                         const BodyBatchOptions &options) {
  if (motion.nr_sequence) {
    auto &sequence = *motion.nr_sequence;
    if (!sequence.asset || !sequence.bvh)
      throw Error("ValueError", "NR source not initialized");
    size_t vertices = 0, bones = 0;
    for (auto &[key, value] : *sequence.asset) {
      if (key == "positions")
        vertices = value.shape[0];
      if (key == "bone_parents")
        bones = value.shape[0];
    }
    std::vector<int32_t> ids(vertices);
    std::iota(ids.begin(), ids.end(), 0);
    auto world = nr_bone_world_matrices(*sequence.asset, *sequence.bvh, frames);
    auto points = nr_skin_vertices(*sequence.asset, world, frames.size(), ids);
    std::vector<Float3> joints(frames.size() * bones);
    for (size_t f = 0; f < frames.size(); ++f)
      for (size_t b = 0; b < bones; ++b)
        for (int k = 0; k < 3; ++k)
          joints[f * bones + b][k] =
              float(world[(f * bones + b) * 16 + k * 4 + 3]) * .01f;
    BodyOutput out;
    out.vertices = at::from_blob(points.data(),
                                 {int64_t(frames.size()), int64_t(vertices), 3},
                                 at::kFloat)
                       .clone();
    out.joints =
        at::from_blob(joints.data(),
                      {int64_t(frames.size()), int64_t(bones), 3}, at::kFloat)
            .clone();
    return out;
  }
  if (!motion.soma_sequence)
    return runtime.motion(model, motion, frames, options);
  if (!motion.soma_template)
    throw Error("ValueError", "SOMA body template not initialized");
  ProfileStage profile("source_motion_with_D2H");
  auto data =
      motion.soma_sequence->metadata.find("soma_shape_params_path")
          ? soma_mhr_motion(*motion.soma_sequence, frames, options.batch_size,
                            motion.zero_fingers)
          : soma_motion(*motion.soma_sequence, *motion.soma_template, frames,
                        options.batch_size, motion.zero_fingers);
  BodyOutput out;
  for (auto &[key, value] : data) {
    if (key == "vertices")
      out.vertices = array_tensor(value);
    else if (key == "joints")
      out.joints = array_tensor(value);
  }
  return out;
}
template <class T>
Array array(const std::vector<T> &v, const char *dtype,
            std::vector<size_t> shape) {
  std::vector<std::byte> bytes(v.size() * sizeof(T));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return make_array(dtype, std::move(shape), false, std::move(bytes));
}
std::vector<Float3> points(const at::Tensor &t) {
  auto cpu = t.to(at::kCPU).contiguous();
  std::vector<Float3> out(cpu.numel() / 3);
  std::memcpy(out.data(), cpu.data_ptr<float>(), out.size() * sizeof(Float3));
  return out;
}
Cache finish_source_features(Cache payload,
                             const std::vector<Float3> &source_points,
                             size_t slots, size_t total,
                             const std::vector<int> &parts,
                             const std::vector<int> &selected,
                             const SourceFeatureOptions &options) {
  auto contact =
      options.ground_contacts
          ? source_ground_contacts(source_points, slots, options.ground_snap)
          : GroundContact{};
  for (auto entry : {std::pair{"ground", &contact.ground},
                     std::pair{"raw_ground", &contact.raw},
                     std::pair{"ground_weights", &contact.weights}})
    payload.emplace_back(entry.first,
                         array(*entry.second, "<f4",
                               options.ground_contacts
                                   ? std::vector<size_t>{total, slots}
                                   : std::vector<size_t>{0, 0}));
  std::vector<SourceContact> maps(total);
  size_t maximum = 0;
  if (options.self_contacts) {
    ProfileStage contact_profile("source_self_contacts");
    auto candidates =
        non_adjacent_source_pairs(parts, selected, options.maximum_part);
    PreparedSourceContacts prepared(parts, candidates);
    for (size_t f = 0; f < total; ++f) {
      std::vector<Float3> frame(source_points.begin() + f * slots,
                                source_points.begin() + (f + 1) * slots);
      auto [threshold, clearance] = prepared.evaluate(frame, options.contact);
      std::vector<SourceContact> groups;
      for (auto &mode : options.contact_modes) {
        if (mode == "threshold_global_topk")
          groups.push_back(threshold);
        else if (mode == "source_clearance_body_pair_topk")
          groups.push_back(clearance);
        else
          throw std::invalid_argument("Unknown self-contact map mode: " + mode);
      }
      maps[f] = merge_source_contacts(groups);
      maximum = std::max(maximum, maps[f].pairs.size());
    }
  }
  std::vector<std::array<int, 2>> pairs(total * maximum, {-1, -1});
  std::vector<float> distances(total * maximum, 0), weights(total * maximum, 0);
  std::vector<int> counts;
  for (size_t f = 0; f < total; ++f) {
    counts.push_back(maps[f].pairs.size());
    std::copy(maps[f].pairs.begin(), maps[f].pairs.end(),
              pairs.begin() + f * maximum);
    std::copy(maps[f].distances.begin(), maps[f].distances.end(),
              distances.begin() + f * maximum);
    std::copy(maps[f].weights.begin(), maps[f].weights.end(),
              weights.begin() + f * maximum);
  }
  payload.emplace_back("self_contact_pair_ids",
                       array(pairs, "<i4", {total, maximum, 2}));
  payload.emplace_back("self_contact_distances",
                       array(distances, "<f4", {total, maximum}));
  payload.emplace_back("self_contact_weights",
                       array(weights, "<f4", {total, maximum}));
  payload.emplace_back("self_contact_counts", array(counts, "<i4", {total}));
  for (auto &item : options.metadata)
    payload.push_back(item);
  Cache ordered;
  for (const auto *key : {"version",
                          "source_data",
                          "source_sequence_key",
                          "template_name",
                          "slots_path",
                          "frame_ids",
                          "smpl_scale",
                          "ground_z",
                          "source_slots",
                          "source_slot_normals",
                          "source_face_rotations",
                          "joints_scaled",
                          "source_slot_part_ids",
                          "selected_slot_ids",
                          "ground",
                          "raw_ground",
                          "ground_weights",
                          "self_contact_pair_ids",
                          "self_contact_distances",
                          "self_contact_weights",
                          "self_contact_counts"}) {
    auto it = std::find_if(payload.begin(), payload.end(),
                           [&](const auto &item) { return item.first == key; });
    if (it != payload.end())
      ordered.push_back(*it);
  }
  return ordered;
}
} // namespace
template <class Store>
Cache collect_smpl_batch_features(
    Store &store, BodyRuntime &runtime, const std::filesystem::path &model,
    const SmplMotion &motion, const std::vector<int32_t> &frames,
    const std::vector<Float3> &reference, const std::vector<Face> &faces,
    const MeshBinding &binding, const std::vector<int> &parts,
    const std::vector<int> &selected, const SourceFeatureOptions &options) {
  size_t total = frames.size(), slots = binding.face_ids.size();
  int chunk = std::max(
      1, std::min(options.chunk_frames ? options.chunk_frames : int(total),
                  10800));
  double minimum = std::numeric_limits<double>::infinity();
  std::vector<int> face_ids;
  for (int id : selected)
    face_ids.push_back(binding.face_ids.at(id));
  size_t joint_count = 0;
  for (size_t start = 0; start < total; start += chunk) {
    size_t end = std::min(total, start + chunk), count = end - start;
    auto body_options = options.body;
    body_options.batch_size = std::min<int>(body_options.batch_size, count);
    body_options.max_batch_size = std::min(body_options.max_batch_size, 10800);
    auto output = source_motion(runtime, model, motion,
                                {frames.begin() + start, frames.begin() + end},
                                body_options);
    size_t vertex_count = output.vertices.size(1);
    joint_count = output.joints.size(1);
    auto vertices = source_to_retarget_frame(points(output.vertices),
                                             motion.model_type,
                                             motion.output_up, vertex_count),
         joints =
             source_to_retarget_frame(points(output.joints), motion.model_type,
                                      motion.output_up, joint_count);
    if (options.ground_align)
      for (size_t f = 0; f < count; ++f)
        for (int toe : {options.left_toe, options.right_toe})
          minimum =
              std::min(minimum, double(joints.at(f * joint_count + toe)[2]));
    float scale = static_cast<float>(options.scale);
    for (auto *v : {&vertices, &joints})
      for (auto &p : *v)
        for (float &x : p)
          x *= scale;
    std::vector<Float3> all_slots, all_normals;
    std::vector<std::array<float, 9>> rotations;
    all_slots.reserve(count * slots);
    all_normals.reserve(count * slots);
    {
      ProfileStage surface_profile("source_surface_binding_and_rotations");
      for (size_t f = 0; f < count; ++f) {
        std::vector<Float3> frame(vertices.begin() + f * vertex_count,
                                  vertices.begin() + (f + 1) * vertex_count);
        auto surface = source_surface(frame, faces, binding);
        all_slots.insert(all_slots.end(), surface.points.begin(),
                         surface.points.end());
        all_normals.insert(all_normals.end(), surface.normals.begin(),
                           surface.normals.end());
        if (options.normal_rotations) {
          auto r = source_face_rotations(frame, reference, faces, face_ids);
          rotations.insert(rotations.end(), r.begin(), r.end());
        }
      }
    }
    store.write("source_slots", start, end,
                array(all_slots, "<f4", {count, slots, 3}));
    store.write("source_slot_normals", start, end,
                array(all_normals, "<f4", {count, slots, 3}));
    store.write("joints_scaled", start, end,
                array(joints, "<f4", {count, joint_count, 3}));
    if (options.normal_rotations)
      store.write("source_face_rotations", start, end,
                  array(rotations, "<f4", {count, selected.size(), 3, 3}));
    std::cout << "[SourceFeatureFeeder] frames=" << end << "/" << total << "\n"
              << std::flush;
  }
  double ground = options.ground_align ? minimum : 0.;
  if (ground >= options.mat_height)
    ground -= options.mat_height;
  float shift = static_cast<float>(ground * options.scale);
  auto source = store.array("source_slots"),
       joints = store.array("joints_scaled");
  for (auto *a : {&source, &joints}) {
    float *data = reinterpret_cast<float *>(const_cast<std::byte *>(a->data));
    for (size_t i = 2; i < a->nbytes / 4; i += 3)
      data[i] -= shift;
  }
  std::vector<Float3> source_points(source.nbytes / sizeof(Float3));
  std::memcpy(source_points.data(), source.data, source.nbytes);
  Cache payload{{"source_slots", source},
                {"source_slot_normals", store.array("source_slot_normals")},
                {"joints_scaled", joints}};
  payload.emplace_back(
      "source_face_rotations",
      options.normal_rotations
          ? store.array("source_face_rotations")
          : array(std::vector<float>{}, "<f4", {total, 0, 3, 3}));
  payload.emplace_back(
      "ground_z",
      array(std::vector<float>{static_cast<float>(ground)}, "<f4", {1}));
  payload.emplace_back(
      "smpl_scale",
      array(std::vector<float>{static_cast<float>(options.scale)}, "<f4", {1}));
  payload.emplace_back("selected_slot_ids",
                       array(selected, "<i4", {selected.size()}));
  payload.emplace_back("source_slot_part_ids",
                       array(parts, "<i4", {parts.size()}));
  payload.emplace_back("frame_ids", array(frames, "<i4", {total}));
  return finish_source_features(std::move(payload), source_points, slots, total,
                                parts, selected, options);
}
namespace {
class MemoryFeatureStore {
  size_t frames_;
  Cache arrays_;
  std::map<std::string, size_t> written_;

public:
  explicit MemoryFeatureStore(size_t frames) : frames_(frames) {}
  void write(const std::string &key, size_t start, size_t end,
             const Array &chunk) {
    if (start != written_[key] || end > frames_ || chunk.shape.empty() ||
        chunk.shape[0] != end - start)
      throw Error("ValueError", "Nonconsecutive memory feature chunk");
    auto it = std::find_if(arrays_.begin(), arrays_.end(),
                           [&](auto &item) { return item.first == key; });
    if (it == arrays_.end()) {
      auto shape = chunk.shape;
      shape[0] = frames_;
      size_t bytes = chunk.itemsize;
      for (auto n : shape)
        bytes *= n;
      arrays_.emplace_back(key, make_array(chunk.dtype, shape, false,
                                           std::vector<std::byte>(bytes)));
      it = arrays_.end() - 1;
    }
    auto &target = it->second;
    if (target.dtype != chunk.dtype ||
        target.shape.size() != chunk.shape.size() ||
        !std::equal(target.shape.begin() + 1, target.shape.end(),
                    chunk.shape.begin() + 1))
      throw Error("ValueError", "Memory feature chunk shape changed");
    std::memcpy(const_cast<std::byte *>(target.data) +
                    start * target.strides[0],
                chunk.data, chunk.nbytes);
    written_[key] = end;
  }
  Array array(const std::string &key) const {
    auto found = written_.find(key);
    if (found == written_.end() || found->second != frames_)
      throw Error("ValueError", "Incomplete memory feature array");
    for (auto &[name, a] : arrays_)
      if (name == key)
        return a;
    throw Error("KeyError", key);
  }
};
} // namespace
void build_smpl_source_features(
    const std::filesystem::path &destination, BodyRuntime &runtime,
    const std::filesystem::path &model, const SmplMotion &motion,
    const std::vector<int32_t> &frames, const std::vector<Float3> &reference,
    const std::vector<Face> &faces, const MeshBinding &binding,
    const std::vector<int> &parts, const std::vector<int> &selected,
    const SourceFeatureOptions &options) {
  ProfileStage profile("source_prepare_total");
  if (destination.extension() == ".npycache") {
    ChunkStore store(destination, frames.size());
    store.finish(collect_smpl_batch_features(store, runtime, model, motion,
                                             frames, reference, faces, binding,
                                             parts, selected, options));
  } else {
    MemoryFeatureStore store(frames.size());
    save_cache(destination,
               collect_smpl_batch_features(store, runtime, model, motion,
                                           frames, reference, faces, binding,
                                           parts, selected, options),
               false);
  }
}
Cache build_smpl_batch_features(
    BodyRuntime &runtime, const std::filesystem::path &model,
    const SmplMotion &motion, const std::vector<int32_t> &frames,
    const std::vector<Float3> &reference, const std::vector<Face> &faces,
    const MeshBinding &binding, const std::vector<int> &parts,
    const std::vector<int> &selected, const SourceFeatureOptions &options) {
  MemoryFeatureStore store(frames.size());
  return collect_smpl_batch_features(store, runtime, model, motion, frames,
                                     reference, faces, binding, parts, selected,
                                     options);
}
} // namespace umr

namespace umr {
double estimate_smpl_stream_ground(BodyRuntime &runtime,
                                   const std::filesystem::path &model,
                                   const SmplMotion &motion,
                                   const std::vector<int32_t> &frames,
                                   const SourceFeatureOptions &options) {
  if (!options.ground_align)
    return 0.;
  double ground = std::numeric_limits<double>::infinity();
  size_t step = std::max(1, options.chunk_frames ? options.chunk_frames
                                                 : options.body.batch_size);
  for (size_t start = 0; start < frames.size(); start += step) {
    size_t end = std::min(frames.size(), start + step);
    auto body = options.body;
    body.batch_size = std::min<int>(body.batch_size, end - start);
    auto output =
        source_motion(runtime, model, motion,
                      {frames.begin() + start, frames.begin() + end}, body);
    size_t joints_count = output.joints.size(1);
    auto joints =
        source_to_retarget_frame(points(output.joints), motion.model_type,
                                 motion.output_up, joints_count);
    for (size_t f = 0; f < end - start; ++f)
      for (int toe : {options.left_toe, options.right_toe})
        ground = std::min(ground, double(joints.at(f * joints_count + toe)[2]));
  }
  if (ground >= options.mat_height)
    ground -= options.mat_height;
  return ground;
}
Cache build_smpl_full_features(
    BodyRuntime &runtime, const std::filesystem::path &model,
    const SmplMotion &motion, const std::vector<int32_t> &frames,
    const std::vector<Float3> &reference, const std::vector<Face> &faces,
    const MeshBinding &binding, const std::vector<int> &parts,
    const std::vector<int> &selected, const std::vector<Float3> &robot_normals,
    const SourceFeatureOptions &options, std::optional<double> stream_ground) {
  if (motion.nr_sequence && options.nr_uniform) {
    auto &sequence = *motion.nr_sequence;
    if (!sequence.asset || !sequence.bvh)
      throw Error("ValueError", "NR source not initialized");
    auto surface =
        nr_skin_surface(*sequence.asset, *sequence.bvh, frames, faces, binding);
    size_t total = frames.size(), slots = binding.face_ids.size(),
           joint_count = surface.joints.size() / total;
    auto positions = source_to_retarget_frame(surface.points, "nr_fbx",
                                              motion.output_up, slots);
    auto normals = source_to_retarget_frame(surface.normals, "nr_fbx",
                                            motion.output_up, slots);
    auto joints = source_to_retarget_frame(surface.joints, "nr_fbx",
                                           motion.output_up, joint_count);
    auto normalize = [](std::vector<Float3> &v) {
      for (auto &p : v) {
        float n = std::max(std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]),
                           1e-12f);
        for (auto &x : p)
          x /= n;
      }
    };
    normalize(normals);
    double ground = stream_ground.value_or(0.);
    if (options.ground_align && !stream_ground) {
      ground = INFINITY;
      for (size_t f = 0; f < total; ++f)
        for (int toe : {options.left_toe, options.right_toe})
          ground =
              std::min(ground, double(joints.at(f * joint_count + toe)[2]));
      if (ground >= options.mat_height)
        ground -= options.mat_height;
    }
    for (auto *v : {&positions, &joints})
      for (auto &p : *v) {
        if (options.ground_align || stream_ground)
          p[2] -= float(ground);
        for (auto &x : p)
          x *= float(options.scale);
      }
    Cache payload{
        {"source_slots", array(positions, "<f4", {total, slots, 3})},
        {"source_slot_normals", array(normals, "<f4", {total, slots, 3})},
        {"joints_scaled", array(joints, "<f4", {total, joint_count, 3})},
        {"source_face_rotations",
         array(std::vector<float>{}, "<f4", {total, 0, 3, 3})},
        {"ground_z", array(std::vector<float>{float(ground)}, "<f4", {1})},
        {"smpl_scale",
         array(std::vector<float>{float(options.scale)}, "<f4", {1})},
        {"selected_slot_ids", array(selected, "<i4", {selected.size()})},
        {"source_slot_part_ids", array(parts, "<i4", {parts.size()})},
        {"frame_ids", array(frames, "<i4", {total})}};
    auto result = finish_source_features(std::move(payload), positions, slots,
                                         total, parts, selected, options);
    if (options.normal_rotations) {
      auto target =
          nr_transport_vectors(*sequence.asset, *sequence.bvh, frames,
                               reference, faces, binding, robot_normals);
      target =
          source_to_retarget_frame(target, "nr_fbx", motion.output_up, slots);
      normalize(target);
      result.emplace_back("normal_targets",
                          array(target, "<f4", {total, slots, 3}));
    }
    return result;
  }
  auto output = source_motion(runtime, model, motion, frames, options.body);
  const size_t total = frames.size(), vertex_count = output.vertices.size(1),
               joint_count = output.joints.size(1),
               slots = binding.face_ids.size();
  auto vertices =
      source_to_retarget_frame(points(output.vertices), motion.model_type,
                               motion.output_up, vertex_count);
  auto joints = source_to_retarget_frame(
      points(output.joints), motion.model_type, motion.output_up, joint_count);
  double ground = stream_ground.value_or(0.);
  if (options.ground_align && !stream_ground) {
    ground = std::numeric_limits<double>::infinity();
    for (size_t f = 0; f < total; ++f)
      for (int toe : {options.left_toe, options.right_toe})
        ground = std::min(ground, double(joints.at(f * joint_count + toe)[2]));
    if (ground >= options.mat_height)
      ground -= options.mat_height;
  }
  if (options.ground_align || stream_ground)
    for (auto *v : {&vertices, &joints})
      for (auto &p : *v)
        p[2] -= float(ground);
  for (auto *v : {&vertices, &joints})
    for (auto &p : *v)
      for (float &x : p)
        x *= float(options.scale);
  std::vector<Float3> all_slots, all_normals, all_targets;
  all_slots.reserve(total * slots);
  all_normals.reserve(total * slots);
  if (options.normal_rotations)
    all_targets.reserve(total * slots);
  for (size_t f = 0; f < total; ++f) {
    std::vector<Float3> frame(vertices.begin() + f * vertex_count,
                              vertices.begin() + (f + 1) * vertex_count);
    auto surface = source_surface(frame, faces, binding);
    all_slots.insert(all_slots.end(), surface.points.begin(),
                     surface.points.end());
    all_normals.insert(all_normals.end(), surface.normals.begin(),
                       surface.normals.end());
    if (options.normal_rotations) {
      auto targets = source_normal_targets(frame, reference, faces,
                                           binding.face_ids, robot_normals);
      all_targets.insert(all_targets.end(), targets.begin(), targets.end());
    }
  }
  if (options.composite) {
    auto &input = *options.composite;
    auto labels = parts;
    auto tpose_normals = binding.normals;
    auto state = bind_composite_racket(
        input.slots, reference, faces, all_slots, all_normals, labels,
        tpose_normals, frames, motion.output_up, ground, options.scale,
        input.source_tpose, input.tpose, input.trajectory, input.nearest_k);
    if (labels != parts)
      throw Error("ValueError", "Composite classification changed between "
                                "template and motion stages");
    if (options.normal_rotations)
      transport_composite_normals(all_targets, robot_normals, state);
    input.state = std::make_shared<CompositeRacket>(std::move(state));
  }
  Cache payload{
      {"source_slots", array(all_slots, "<f4", {total, slots, 3})},
      {"source_slot_normals", array(all_normals, "<f4", {total, slots, 3})},
      {"joints_scaled", array(joints, "<f4", {total, joint_count, 3})},
      {"source_face_rotations",
       array(std::vector<float>{}, "<f4", {total, 0, 3, 3})},
      {"ground_z", array(std::vector<float>{float(ground)}, "<f4", {1})},
      {"smpl_scale",
       array(std::vector<float>{float(options.scale)}, "<f4", {1})},
      {"selected_slot_ids", array(selected, "<i4", {selected.size()})},
      {"source_slot_part_ids", array(parts, "<i4", {parts.size()})},
      {"frame_ids", array(frames, "<i4", {total})}};
  auto result = finish_source_features(std::move(payload), all_slots, slots,
                                       total, parts, selected, options);
  if (options.normal_rotations)
    result.emplace_back("normal_targets",
                        array(all_targets, "<f4", {total, slots, 3}));
  return result;
}
} // namespace umr
