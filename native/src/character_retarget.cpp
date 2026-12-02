#include "umr/character_retarget.hpp"
#include "umr/character_segments.hpp"
#include "umr/character_surface.hpp"
#include "umr/frame_options.hpp"
#include "umr/motion.hpp"
#include "umr/numerics.hpp"
#include "umr/object_collision.hpp"
#include "umr/pickle.hpp"
#include "umr/random.hpp"
#include "umr/robot_xml.hpp"
#include "umr/slots.hpp"
#include "umr/source_cache.hpp"
#include "umr/trajectory.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
namespace umr {
namespace {
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? v.boolean
                                       : std::stod(v.text);
}
double num(const Value &v, const char *k) {
  auto *p = v.find(k);
  if (!p)
    throw Error("AttributeError", std::string("missing argument ") + k);
  return number(*p);
}
std::string text(const Value &v, const char *k, std::string fallback = {}) {
  auto *p = v.find(k);
  return p ? p->text : fallback;
}
bool boolean(const Value &v, const char *k, bool fallback) {
  auto *p = v.find(k);
  if (!p || p->kind == Value::Kind::Null)
    return fallback;
  if (p->kind != Value::Kind::String)
    return p->truth();
  auto s = p->text;
  for (char &c : s)
    c = std::tolower(static_cast<unsigned char>(c));
  auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  s = a == std::string::npos ? "" : s.substr(a, b - a + 1);
  return !s.empty() && s != "0" && s != "false" && s != "off" && s != "no";
}
template <class T>
Array array(const std::vector<T> &v, const char *dtype,
            std::vector<size_t> shape) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return make_array(dtype, shape, false, std::move(b));
}
std::string name(const mjModel *m, mjtObj type, int id) {
  auto *s = mj_id2name(m, type, id);
  return s ? s : "";
}
double height(const std::vector<Float3> &points, std::string axis) {
  if (points.empty())
    throw Error("ValueError", "Height points must have shape (N, 3)");
  Float3 lo = points[0], hi = points[0], extent;
  for (auto p : points)
    for (int k = 0; k < 3; ++k) {
      if (std::isnan(p[k]) || p[k] <= lo[k])
        lo[k] = p[k];
      if (std::isnan(p[k]) || p[k] >= hi[k])
        hi[k] = p[k];
    }
  for (int k = 0; k < 3; ++k)
    extent[k] = hi[k] - lo[k];
  if (axis.empty())
    axis = "auto";
  for (char &c : axis)
    c = std::tolower(static_cast<unsigned char>(c));
  int maximum = 0;
  for (int k = 1; k < 3; ++k)
    if (extent[k] > extent[maximum] || std::isnan(extent[k]))
      maximum = k;
  double h;
  if (axis == "x" || axis == "y" || axis == "z")
    h = extent[axis[0] - 'x'];
  else if (axis == "max")
    h = extent[maximum];
  else if (axis == "auto")
    h = extent[1] > .6 * double(extent[maximum]) ? extent[1] : extent[maximum];
  else
    throw Error("ValueError", "Unsupported height axis");
  if (!std::isfinite(h) || h <= 1e-8)
    throw Error("ValueError", "Could not infer height from extents");
  return h;
}
CharacterTransforms slice(const CharacterTransforms &t, size_t a, size_t b) {
  return {t.names, t.positions.slice(0, a, b), t.rotations.slice(0, a, b)};
}
void scale_points(std::vector<Float3> &v, double ground, double scale) {
  for (auto &p : v) {
    p[2] -= float(ground);
    for (float &x : p)
      x *= float(scale);
  }
}
} // namespace
void retarget_character(Value args, const std::filesystem::path &root) {
  auto config = *args.find("config_data"),
       source = config_section(config, "source_character"),
       robot = robot_config(config);
  auto segments = character_segments(config);
  auto *data_path = args.find("data");
  if (!data_path || data_path->kind == Value::Kind::Null ||
      !std::filesystem::exists(data_path->text))
    throw Error("FileNotFoundError", "Character motion data not found");
  const std::string source_path = data_path->text;
  auto collection = read_character_collection(source_path, root);
  auto seq_key = text(args, "seq_key");
  int sequence = num(args, "seq_index");
  if (!seq_key.empty()) {
    auto it = std::find_if(collection.begin(), collection.end(),
                           [&](auto &p) { return p.first == seq_key; });
    if (it == collection.end())
      throw Error("KeyError", "Sequence key not found: " + seq_key);
    sequence = it - collection.begin();
  }
  if (sequence < 0 || size_t(sequence) >= collection.size())
    throw Error("IndexError", "seq_index outside collection");
  auto &motion = collection[sequence].second;
  seq_key = collection[sequence].first;
  auto ids =
      slice_frames(motion.frames.size(0), num(args, "start"), num(args, "end"),
                   num(args, "stride"), num(args, "max_frames"));
  std::vector<int64_t> selected_frames;
  for (int i : ids)
    selected_frames.push_back(i < 0 ? motion.frames.size(0) + i : i);
  auto frame_tensor = at::tensor(selected_frames, at::kLong);
  bool convert = boolean(source, "to_smpl_frame", true);
  auto surface = character_surface(
      text(args, "source_xml"),
      text(source, "point_cloud_center", text(robot, "point_cloud_center")),
      text(source, "visual_geom_policy", "auto"), convert);
  auto transforms =
      character_transforms(read_character_skeleton(text(args, "source_xml")),
                           motion.frames.index_select(0, frame_tensor));
  auto source_slots = load_slots(text(args, "slots"), text(args, "source_name"),
                                 text(args, "slots_field"));
  auto robot_slots = load_slots(text(args, "slots"), text(args, "robot_name"),
                                text(args, "slots_field"));
  if (source_slots.points.size() != robot_slots.points.size())
    throw Error("ValueError", "Source and robot slot counts differ");
  auto binding = bind_character(surface, source_slots.points,
                                num(args, "bind_nearest_vertex_k"), convert);
  size_t count = ids.size(), width = source_slots.points.size(),
         chunk = num(args, "stream_chunk_frames") > 0
                     ? size_t(num(args, "stream_chunk_frames"))
                     : count;
  double ground = 0;
  auto align = text(args, "source_ground_align");
  if (align == "ground_min") {
    double minimum = INFINITY;
    for (size_t start = 0; start < count; start += chunk) {
      auto world = character_world_slots(
          binding, slice(transforms, start, std::min(count, start + chunk)),
          convert);
      float low = INFINITY;
      for (auto p : world.points)
        if (std::isnan(p[2]) || p[2] <= low)
          low = p[2];
      minimum = std::min(minimum, double(low));
    }
    if (std::isfinite(minimum)) {
      ground = minimum;
      if (ground >= num(args, "mat_height"))
        ground -= num(args, "mat_height");
    }
  } else if (align != "none" && align != "raw" && align != "off" &&
             align != "false" && align != "0")
    throw Error("ValueError", "Unsupported source_ground_align");
  double human = num(args, "source_height");
  if (!(human > 0))
    human = height(surface.vertices, text(args, "source_height_axis"));
  double robot_height = num(args, "robot_height");
  if (!(robot_height > 0)) {
    auto points = robot_slots.points;
    if (text(args, "slots_field") != "target_points")
      try {
        points =
            load_slots(text(args, "slots"), robot_slots.name, "target_points")
                .points;
      } catch (const std::exception &) {
      }
    robot_height = height(points, text(args, "robot_height_axis"));
    args.set("robot_height", Value::floating(robot_height));
  }
  double scale = robot_height / std::max(human, 1e-8);
  auto joints = transforms.positions.contiguous();
  std::vector<Float3> source_joints(joints.numel() / 3);
  std::memcpy(source_joints.data(), joints.data_ptr<float>(),
              joints.numel() * 4);
  if (convert)
    for (auto &p : source_joints)
      p = {p[1], p[2], p[0]};
  scale_points(source_joints, ground, scale);
  FrameInput prototype;
  prototype.point_costs.assign(width, 0);
  prototype.normal_costs = std::vector<double>(width, 0);
  auto uniform = config_section(config_section(config, "solver"),
                                "uniform_surface_sample");
  if (boolean(uniform, "enabled", false)) {
    int wanted =
        uniform.find("num_slots") ? number(*uniform.find("num_slots")) : 256;
    wanted = std::min<int>(width, std::max(0, wanted));
    if (wanted) {
      Pcg64 rng(num(args, "seed"));
      for (auto i : rng.choice(width, wanted))
        prototype.selected.push_back(i);
      std::sort(prototype.selected.begin(), prototype.selected.end());
    }
    double pc = uniform.find("point_cost") ? number(*uniform.find("point_cost"))
                                           : 1,
           nc = uniform.find("normal_cost")
                    ? number(*uniform.find("normal_cost"))
                    : 0;
    for (int i : prototype.selected) {
      prototype.point_costs[i] = pc;
      prototype.normal_costs->at(i) = nc;
    }
    if (boolean(uniform, "disable_self_contact", true))
      args.set("self_contact_map_cost", Value::floating(0));
  } else {
    prototype.selected =
        sample_character_slots(binding.parts, segments, num(args, "seed"));
    for (size_t i = 0; i < width; ++i)
      for (auto &s : segments)
        if (binding.parts[i] == s.id) {
          prototype.point_costs[i] = s.point_cost;
          prototype.normal_costs->at(i) = s.normal_cost;
        }
  }
  auto options = frame_options(args);
  bool needs_object = options.object_cost > 0 || options.object_hard ||
                      options.object_penetration_cost > 0;
  std::optional<ObjectSource> objects;
  if (needs_object) {
    std::vector<Float3> all;
    for (size_t start = 0; start < count; start += chunk) {
      auto world = character_world_slots(
          binding, slice(transforms, start, std::min(count, start + chunk)),
          convert);
      scale_points(world.points, ground, scale);
      all.insert(all.end(), world.points.begin(), world.points.end());
    }
    objects = load_object_source(args, root, ids, all, width, scale);
    options = frame_options(args);
  }
  auto output = std::filesystem::path(text(args, "out"));
  if (!output.parent_path().empty())
    std::filesystem::create_directories(output.parent_path());
  auto xml = prepare_robot_xml(args, root);
  char error[4096];
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(
      mj_makeData(model.get()), mj_deleteData);
  auto *m = model.get();
  auto *d = data.get();
  std::vector<std::string> joint_names;
  auto *limits = robot.find("joint_limits");
  for (int j = 0; j < m->njnt; ++j)
    if (m->jnt_type[j] == mjJNT_HINGE || m->jnt_type[j] == mjJNT_SLIDE) {
      auto label = name(m, mjOBJ_JOINT, j);
      if (label.empty())
        label = "joint_" + std::to_string(j);
      joint_names.push_back(label);
      prototype.joint_qpos.push_back(m->jnt_qposadr[j]);
      prototype.joint_dofs.push_back(m->jnt_dofadr[j]);
      double lo = m->jnt_limited[j] ? m->jnt_range[2 * j] : -INFINITY,
             hi = m->jnt_limited[j] ? m->jnt_range[2 * j + 1] : INFINITY;
      if (auto *p = limits ? limits->find(label) : nullptr) {
        if (p->kind != Value::Kind::Array || p->items.size() != 2)
          throw Error("ValueError", "joint limit must contain two numbers");
        double a = std::max(lo, number(p->items[0])),
               b = std::min(hi, number(p->items[1]));
        if (a <= b) {
          lo = a;
          hi = b;
        }
      }
      options.limits.push_back(
          {j, m->jnt_dofadr[j], m->jnt_qposadr[j], lo, hi});
    }
  if (auto *boxes = robot.find("dof_max_dq_box"))
    for (auto &[label, value] : boxes->entries) {
      int j = mj_name2id(m, mjOBJ_JOINT, label.c_str());
      if (j < 0 ||
          (m->jnt_type[j] != mjJNT_HINGE && m->jnt_type[j] != mjJNT_SLIDE))
        continue;
      double maximum = std::abs(number(value));
      if (!std::isfinite(maximum) || maximum <= 0)
        throw Error("ValueError", "dof_max_dq_box must be positive finite");
      options.dof_boxes.push_back({m->jnt_dofadr[j], maximum});
    }
  auto slots = bind_robot_slots(m, config, robot_slots.points, "character",
                                num(args, "bind_nearest_vertex_k"),
                                args.find("project_robot_slots")->truth());
  std::vector<Float3> robot_normals;
  auto normal_mode = text(args, "surface_normal_cost_mode");
  if (normal_mode == "tpose_offset") {
    auto tpose_config = config, tpose_robot = robot;
    tpose_robot.set("sample_pose", Value::string("tpose"));
    tpose_config.set("robot", tpose_robot);
    std::unique_ptr<mjData, decltype(&mj_deleteData)> reference(mj_makeData(m),
                                                                mj_deleteData);
    auto q = robot_sample_qpos(m, tpose_config, "character");
    std::copy(q.begin(), q.end(), reference->qpos);
    mj_forward(m, reference.get());
    auto center = point_cloud_center(m, reference.get(),
                                     *robot.find("point_cloud_center"));
    std::vector<int> indices(width);
    std::iota(indices.begin(), indices.end(), 0);
    auto world = template_world(reference.get(), slots, indices, true);
    auto normals =
        matmul({reinterpret_cast<double *>(world.data()), width, 3, 3, 1},
               {center.rotation.data(), 3, 3, 3, 1});
    for (size_t i = 0; i < width; ++i) {
      double norm = std::max(row_norm3(normals.data() + 3 * i), 1e-12);
      Float3 first;
      for (int k = 0; k < 3; ++k)
        first[k] = float(normals[3 * i + k] / norm);
      if (convert)
        first = {first[1], first[2], first[0]};
      Vec3 second{first[0], first[1], first[2]};
      norm = std::max(row_norm3(second.data()), 1e-12);
      robot_normals.push_back({float(second[0] / norm), float(second[1] / norm),
                               float(second[2] / norm)});
    }
  } else if (normal_mode != "direct")
    throw Error("ValueError", "Unknown surface-normal-cost-mode");
  CollisionCache all;
  std::optional<CollisionCache> self_cache, ground_cache;
  for (int g = 0; g < m->ngeom; ++g) {
    auto body = name(m, mjOBJ_BODY, m->geom_bodyid[g]),
         label = name(m, mjOBJ_GEOM, g) + " " + body;
    for (char &c : label)
      c = std::tolower(static_cast<unsigned char>(c));
    if (label.starts_with(' '))
      label.erase(label.begin());
    if (label.ends_with(' '))
      label.pop_back();
    all.labels.push_back(label);
    if (body == "world" && (label.find("floor") != std::string::npos ||
                            label.find("ground") != std::string::npos ||
                            m->geom_type[g] == mjGEOM_PLANE))
      all.ground_geoms.push_back(g);
    if (body != "world" && label.find("floor") == std::string::npos &&
        label.find("ground") == std::string::npos &&
        (m->geom_contype[g] != 0 || m->geom_conaffinity[g] != 0))
      all.robot_geoms.push_back(g);
  }
  if (options.self_hard || options.self_penetration_cost > 0)
    self_cache = all;
  if (options.ground_hard && options.ground_collision)
    ground_cache = all;
  auto object_collision =
      build_object_collision(xml, objects ? &*objects : nullptr, m, args);
  mj_resetData(m, d);
  std::vector<double> initial(d->qpos, d->qpos + m->nq);
  for (int q : prototype.joint_qpos)
    initial[q] = 0;
  initial = clamp_joint_ranges(m, initial, options.limits);
  auto joint_id = [&](const char *s) {
    auto i = std::find(transforms.names.begin(), transforms.names.end(), s);
    return i == transforms.names.end() ? 0 : int(i - transforms.names.begin());
  };
  if (initial.size() < 7)
    throw Error("ValueError", "Cannot assign root pose to robot qpos");
  auto heading = source_heading(source_joints[joint_id("left_thigh")],
                                source_joints[joint_id("right_thigh")], true);
  for (int k = 0; k < 3; ++k)
    initial[k] = source_joints[joint_id("pelvis")][k];
  std::copy(heading.begin(), heading.end(), initial.begin() + 3);
  SourceSurface chunk_surface;
  std::vector<Float3> targets;
  GroundContact contact;
  size_t chunk_begin = 0;
  auto reader = [&](size_t f) {
    if (f % chunk == 0) {
      chunk_begin = f;
      auto t = slice(transforms, f, std::min(count, f + chunk));
      chunk_surface = character_world_slots(binding, t, convert);
      scale_points(chunk_surface.points, ground, scale);
      if (options.ground_cost > 0 || options.anchor_cost > 0)
        contact = source_ground_contacts(
            chunk_surface.points, width,
            num(args, "ground_contact_map_snap_threshold"));
      if (normal_mode == "tpose_offset")
        targets = character_normal_targets(binding, t, robot_normals, convert);
    }
    size_t offset = (f - chunk_begin) * width;
    FrameInput input = prototype;
    input.qpos = initial;
    input.normals = std::vector<Vec3>{};
    if (normal_mode == "tpose_offset")
      input.normal_targets = std::vector<Vec3>{};
    for (size_t i = 0; i < width; ++i) {
      auto p = chunk_surface.points[offset + i],
           n = chunk_surface.normals[offset + i];
      input.source.push_back({p[0], p[1], p[2]});
      input.normals->push_back({n[0], n[1], n[2]});
      if (input.normal_targets) {
        auto v = targets[offset + i];
        input.normal_targets->push_back({v[0], v[1], v[2]});
      }
    }
    if (options.ground_cost > 0 || options.anchor_cost > 0) {
      input.ground_distances =
          std::vector<double>(contact.ground.begin() + offset,
                              contact.ground.begin() + offset + width);
      input.ground_weights =
          std::vector<double>(contact.weights.begin() + offset,
                              contact.weights.begin() + offset + width);
    }
    if (options.self_contact_cost > 0) {
      std::vector<Float3> p(chunk_surface.points.begin() + offset,
                            chunk_surface.points.begin() + offset + width);
      auto c = character_self_contacts(p, binding.parts, prototype.selected,
                                       num(args, "self_contact_map_threshold"),
                                       num(args, "self_contact_map_max_pairs"));
      input.self_contact = SelfContact{
          c.pairs,
          std::vector<double>(c.distances.begin(), c.distances.end()),
          std::vector<double>(c.distances.size(), 1.0)};
    }
    if (objects)
      input.object_contact = objects->frame(f);
    return input;
  };
  TrajectoryOptions settings;
  settings.frames = count;
  settings.initial_iterations = num(args, "pose_init_iters");
  bool progress = false;
  if (auto *v = std::getenv("HUMANOID_BATCH_PROGRESS")) {
    std::string s(v);
    auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    progress = a != s.npos && s.substr(a, b - a + 1) == "1";
  }
  if (progress)
    std::cout << "__HUMANOID_BATCH_PROGRESS__ 0 " << count << std::endl;
  settings.observer = [&](size_t f, bool, const FrameResult *result) {
    if (result && progress)
      std::cout << "__HUMANOID_BATCH_PROGRESS__ " << f + 1 << ' ' << count
                << std::endl;
  };
  auto result =
      solve_trajectory(m, d, slots, reader, options, settings,
                       self_cache ? &*self_cache : nullptr,
                       ground_cache ? &*ground_cache : nullptr,
                       object_collision ? &object_collision->cache : nullptr);
  Cache payload{
      {"qpos", array(result.selected.qpos, "<f4", {count, size_t(m->nq)})},
      {"fps", array(std::vector<float>{float(
                        motion.fps / std::max(1, int(num(args, "stride"))))},
                    "<f4", {1})},
      {"frame_ids", array(ids, "<i4", {count})},
      {"robot_xml", unicode_scalar(xml.string())},
      {"robot_name", unicode_scalar(text(args, "robot_name"))},
      {"robot_joint_names", object_string_array(joint_names)},
      {"source_data", unicode_scalar(source_path)},
      {"source_sequence_key", unicode_scalar(seq_key)},
      {"source_format", unicode_scalar("mimickit_motion_pkl")},
      {"smpl_scale", array(std::vector<float>{float(scale)}, "<f4", {1})},
      {"ground_z", array(std::vector<float>{float(ground)}, "<f4", {1})}};
  save_result_npz(output, payload, true);
}
} // namespace umr
