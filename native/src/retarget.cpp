#include "umr/retarget.hpp"
#include "umr/body_asset.hpp"
#include "umr/composite_racket.hpp"
#include "umr/frame_options.hpp"
#include "umr/local_regions.hpp"
#include "umr/lqr.hpp"
#include "umr/object_collision.hpp"
#include "umr/object_source.hpp"
#include "umr/pickle.hpp"
#include "umr/profile.hpp"
#include "umr/robot_xml.hpp"
#include "umr/source_cache.hpp"
#include "umr/trajectory.hpp"
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <unistd.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
namespace umr {
namespace {
// Keep MuJoCo legacy XML loader state out of concurrent model initialization.
// No MuJoCo solve or trajectory operation holds this lock.
std::mutex model_initialization;

double number(const Value &v) {
  if (v.kind == Value::Kind::Float)
    return v.real;
  if (v.kind == Value::Kind::Bool)
    return v.boolean;
  return std::stod(v.text);
}
double num(const Value &args, const char *key) {
  return number(*args.find(key));
}
std::string text(const Value &args, const char *key) {
  return args.find(key)->text;
}
std::string name(const mjModel *m, mjtObj kind, int id) {
  auto *s = mj_id2name(m, kind, id);
  return s ? s : "";
}
std::string lower(std::string value) {
  for (char &c : value)
    c = std::tolower(static_cast<unsigned char>(c));
  return value;
}
template <class T>
Array array(const std::vector<T> &v, const char *dtype,
            std::vector<size_t> shape) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  if (!b.empty())
    std::memcpy(b.data(), v.data(), b.size());
  return make_array(dtype, shape, false, std::move(b));
}
std::string sha256_stream(std::istream &input) {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
    throw Error("RuntimeError", "Cannot initialize SHA-256");
  std::array<char, 65536> buffer;
  while (input) {
    input.read(buffer.data(), buffer.size());
    if (EVP_DigestUpdate(ctx.get(), buffer.data(), input.gcount()) != 1)
      throw Error("RuntimeError", "Cannot update motion SHA-256");
  }
  if (input.bad() || !input.eof()) throw Error("OSError", "Cannot read motion while hashing");
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned size = 0;
  if (EVP_DigestFinal_ex(ctx.get(), digest, &size) != 1 || size != 32)
    throw Error("RuntimeError", "Cannot finish motion SHA-256");
  const char *hex = "0123456789abcdef";
  std::string encoded;
  encoded.reserve(size * 2);
  for (unsigned i = 0; i < size; ++i) {
    encoded.push_back(hex[digest[i] >> 4]);
    encoded.push_back(hex[digest[i] & 15]);
  }
  return encoded;
}
std::string file_sha256(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw Error("OSError", "Cannot open source file for hashing: " + path.string());
  return sha256_stream(input);
}

std::string asset_sha256(const std::filesystem::path &path) {
  namespace fs = std::filesystem;
  if (!fs::is_directory(path)) return file_sha256(path);
  // load_cache also accepts directory caches with a manifest and NPY members.
  std::vector<fs::path> members{path / "manifest.json"};
  for (const auto &entry : fs::directory_iterator(path))
    if (entry.path().extension() == ".npy" && entry.is_regular_file())
      members.push_back(entry.path());
  std::sort(members.begin(), members.end());
  auto hashes = Value::object();
  for (const auto &member : members)
    hashes.set(member.filename().generic_string(), Value::string(file_sha256(member)));
  std::istringstream manifest(hashes.json());
  return sha256_stream(manifest);
}

class ReferenceAssetHashes final : public SourceAssetObserver {
public:
  void file(const std::filesystem::path &path, bool regenerated = false) override {
    // Keep the reader's path to detect replacement of a symlink or its target.
    auto absolute = std::filesystem::absolute(path);
    if (regenerated || !files_.contains(absolute))
      files_[absolute] = asset_sha256(absolute);
  }
  void smplx_model(const std::filesystem::path &path, const std::string &gender) override {
    auto key = std::pair{path, gender};
    if (models_.contains(key)) return;
    auto resolved = resolve_body_asset(path, gender, false);
    for (const auto &source : resolved.files) file(source);
    models_.emplace(std::move(key), std::move(resolved.files));
  }
  void verify() const {
    for (const auto &[key, files] : models_)
      if (resolve_body_asset(key.first, key.second, false).files != files)
        throw Error("ValueError", "SMPL-X model selection changed during reference cache access");
    for (const auto &[path, digest] : files_)
      if (asset_sha256(path) != digest)
        throw Error("ValueError", "Source asset changed during reference cache access: " + path.string());
  }
  std::string manifest() const {
    auto result = Value::object();
    for (const auto &[path, digest] : files_) result.set(path.generic_string(), Value::string(digest));
    return result.json();
  }
private:
  std::map<std::filesystem::path, std::string> files_;
  std::map<std::pair<std::filesystem::path, std::string>, std::vector<std::filesystem::path>> models_;
};

std::string source_data_sha256(const Value &args) {
  namespace fs = std::filesystem;
  fs::path path = text(args, "data");
  if (!fs::is_directory(path)) return file_sha256(path);

  // Reuse the motion reader's selection rules for sequence indexes, aliases,
  // NR datasets and flat NPY inputs. Hash selected members under stable names.
  auto motion = select_smpl_motion(path, text(args, "seq_key"), num(args, "seq_index")).second;
  std::vector<fs::path> members;
  if (motion.nr_sequence) {
    members = {motion.nr_sequence->fbx_path, motion.nr_sequence->bvh_path};
  } else if (motion.source_format == "smplx_npy_sequence") {
    for (auto &entry : fs::directory_iterator(path))
      if (entry.path().extension() == ".npy" && entry.is_regular_file())
        members.push_back(entry.path());
  } else {
    members.push_back(motion.source_file);
  }
  std::sort(members.begin(), members.end());
  auto hashes = Value::object();
  for (const auto &member : members)
    hashes.set(fs::relative(member, path).generic_string(), Value::string(file_sha256(member)));
  std::istringstream manifest(hashes.json());
  return sha256_stream(manifest);
}
// Publish immutable snapshots. Directory caches use the existing staged rename;
// for an NPZ link the completed archive into place without replacing a winner.
void save_reference_cache(const std::filesystem::path &path, const Cache &arrays) {
  namespace fs = std::filesystem;
  if (path.extension() == ".npycache") {
    save_cache(path, arrays);
    return;
  }
  auto parent = path.parent_path();
  if (parent.empty()) parent = ".";
  fs::create_directories(parent);
  std::string temporary = (parent / ("." + path.filename().string() + ".XXXXXX")).string();
  int fd = mkstemp(temporary.data());
  if (fd < 0) throw Error("OSError", "Cannot stage reference cache");
  close(fd);
  struct Cleanup {
    std::string path;
    ~Cleanup() { std::error_code error; fs::remove(path, error); }
  } cleanup{temporary};
  save_result_npz(temporary, arrays, false);
  fs::create_hard_link(temporary, path);
}
} // namespace
void retarget_smpl_cached(Value args, const std::filesystem::path &root) {
  const char *progress = std::getenv("HUMANOID_BATCH_PROGRESS");
  retarget_smpl_cached(std::move(args), root, std::cout,
                       progress && std::string_view(progress) == "1");
}
void retarget_smpl_cached(Value args, const std::filesystem::path &root,
                          std::ostream &log, bool report_progress,
                          const RetargetHooks *hooks) {
  auto *cancel = hooks && hooks->check_cancelled ? &hooks->check_cancelled : nullptr;
  if (cancel)
    (*cancel)();
  auto *cache_path = args.find("source_feature_cache");
  bool cached = cache_path && cache_path->kind != Value::Kind::Null;
  const std::string cache_filename = cached ? cache_path->text : "";
  bool batch_source = args.find("native_batch_source") &&
                      args.find("native_batch_source")->truth();
  const auto *output = args.find("reference_source_cache_output");
  std::filesystem::path snapshot_path;
  if (output) {
    if (output->kind != Value::Kind::String || output->text.empty())
      throw Error("ValueError", "Expected a reference source cache output path");
    snapshot_path = output->text;
    if (snapshot_path.extension() != ".npz" && snapshot_path.extension() != ".npycache")
      throw Error("ValueError", "Reference cache requires .npz or .npycache");
    if (std::filesystem::exists(snapshot_path))
      throw Error("FileExistsError", "Reference cache destination already exists");
  }
  bool prepare_only = batch_source && args.find("prepare_source_cache_only") &&
                      args.find("prepare_source_cache_only")->truth();
  if (output && (cached || prepare_only))
    throw Error("ValueError", "Reference cache capture requires uncached full source");
  Cache arrays;
  std::optional<ProfileStage> cache_profile;
  if (cached && !prepare_only) {
    cache_profile.emplace("cache_load");
    arrays = load_cache(cache_filename);
    cache_profile.reset();
  }
  bool snapshot = std::any_of(arrays.begin(), arrays.end(), [](const auto &entry) {
    return entry.first == "reference_cache_schema";
  });
  if (!snapshot && std::any_of(arrays.begin(), arrays.end(), [](const auto &entry) {
        return entry.first.starts_with("reference_");
      }))
    throw Error("ValueError", "Incomplete reference cache: missing reference_cache_schema");
  bool reference_full = output || snapshot || (args.find("reference_full_source") &&
                                                args.find("reference_full_source")->truth());
  if (reference_full && prepare_only)
    throw Error("ValueError", "Conflicting source cache capture modes");
  bool full_source = reference_full || (!cached && !batch_source);
  if (batch_source && !full_source && text(args, "body_segment_module") ==
                          "retarget_body_segment_surface_adapt")
    throw Error(
        "ValueError",
        "Unsupported body-segment module "
        "'retarget_body_segment_surface_adapt'; expected one of: "
        "retarget_body_segment_surface, retarget_body_segment_surface_hoi_hsi");
  args.set("native_full_source", Value::logical(full_source));
  // Source setup selects NR's legacy sampling by native_batch_source. Keep
  // output publication independent of that source-generation choice.
  if (reference_full) args.set("native_batch_source", Value::logical(false));
  std::string motion_digest;
  if (!snapshot_path.empty() || snapshot)
    motion_digest = source_data_sha256(args);
  ReferenceAssetHashes source_assets;
  auto setup = prepare_smpl_source(args, root,
      !snapshot_path.empty() || snapshot ? &source_assets : nullptr);
  if (cancel)
    (*cancel)();
  if (snapshot && source_data_sha256(args) != motion_digest)
    throw Error("ValueError", "Source motion changed while validating reference cache");
  if (snapshot) source_assets.verify();
  if (prepare_only) {
    if (!cached)
      throw Error("ValueError",
                  "--prepare-source-cache-only requires --source-feature-cache");
    BodyRuntime runtime(&log);
    build_smpl_source_features(
        cache_filename, runtime, text(args, "smplx_model_dir"), setup.motion,
        setup.frames, setup.reference, setup.faces, setup.binding, setup.parts,
        setup.selected, setup.options);
    return;
  }
  auto field = [&](const char *key) -> const Array & {
    for (auto &[k, a] : arrays)
      if (k == key)
        return a;
    throw Error("KeyError", key);
  };
  if (cached) {
    if (array_tensor(field("version")).reshape({-1})[0].item<int>() != 1)
      throw Error("ValueError", "Unsupported source feature cache version");
    for (auto &[key, expected] : setup.options.metadata) {
      if (key == "version")
        continue;
      if (unicode_scalar_text(field(key.c_str())) !=
          unicode_scalar_text(expected))
        throw Error("ValueError", "Incompatible source feature cache: " + key);
    }
    auto check_ids = [&](const char *key, const auto &expected) {
      auto a = array_tensor(field(key)).to(at::kInt).contiguous();
      if (a.dim() != 1 || size_t(a.numel()) != expected.size() ||
          std::memcmp(a.data_ptr<int>(), expected.data(), expected.size() * 4))
        throw Error("ValueError",
                    std::string("Incompatible source feature cache: ") + key);
    };
    check_ids("frame_ids", setup.frames);
    check_ids("source_slot_part_ids", setup.parts);
    check_ids("selected_slot_ids", setup.selected);
    double cached_scale =
        array_tensor(field("smpl_scale")).reshape({-1})[0].item<double>();
    if (std::abs(cached_scale - setup.options.scale) >
        1e-8 + 1e-5 * std::abs(setup.options.scale))
      throw Error("ValueError",
                  "Incompatible source feature cache: smpl_scale");
  }
  std::filesystem::path xml;
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(nullptr,
                                                           mj_deleteModel);
  {
    std::lock_guard lock(model_initialization);
    xml = prepare_robot_xml(args, root);
    char error[4096];
    model.reset(mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)));
    if (!model)
      throw Error("ValueError", error);
  }
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(
      mj_makeData(model.get()), mj_deleteData);
  auto *m = model.get();
  auto *d = data.get();
  auto &config = *args.find("config_data");
  auto robot = robot_config(config);
  auto options = frame_options(args);
  options.check_cancelled = cancel;
  FrameInput prototype;
  prototype.selected = setup.selected;
  prototype.point_costs = setup.point_costs;
  prototype.normal_costs = setup.normal_costs;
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
      double lo = m->jnt_limited[j] ? m->jnt_range[j * 2] : -INFINITY,
             hi = m->jnt_limited[j] ? m->jnt_range[j * 2 + 1] : INFINITY;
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
  auto slots = profile_call("robot_binding", [&] {
    return bind_robot_slots(m, config, setup.robot_slots.points,
                            setup.model_type,
                            num(args, "bind_nearest_vertex_k"),
                            args.find("project_robot_slots")->truth());
  });
  if (auto *prepared = args.find("local_region_prepared")) {
    auto regions = load_local_regions(std::filesystem::path(prepared->text) /
                                      "regions.npz");
    if (setup.parts != regions.parts)
      throw Error("AssertionError", "Source region labels differ");
    auto audit =
        apply_local_regions(m, config, setup.model_type, slots, regions);
    if (auto *directory = args.find("local_region_audit_dir")) {
      std::filesystem::path path = directory->text;
      auto source =
          source_surface(setup.template_vertices, setup.faces, setup.binding);
      std::vector<uint8_t> selected(setup.parts.size(), 0);
      for (int i : setup.selected)
        selected.at(i) = 1;
      std::vector<std::string> bodies;
      for (int g : slots.geom_ids)
        bodies.push_back(name(m, mjOBJ_BODY, m->geom_bodyid[g]));
      Cache mapping{
          {"source_points",
           array(source.points, "<f4", {source.points.size(), 3})},
          {"source_joints", array(setup.template_joints, "<f4",
                                  {setup.template_joints.size(), 3})},
          {"source_joint_names", setup.joint_names.empty()
                                     ? object_none_scalar()
                                     : unicode_strings(setup.joint_names)},
          {"source_vertices", array(setup.template_vertices, "<f4",
                                    {setup.template_vertices.size(), 3})},
          {"source_faces", array(setup.faces, "<i4", {setup.faces.size(), 3})},
          {"source_part_ids", array(setup.parts, "<i4", {setup.parts.size()})},
          {"robot_points", array(audit.world, "<f8", {audit.world.size(), 3})},
          {"robot_geom_ids",
           array(slots.geom_ids, "<i4", {slots.geom_ids.size()})},
          {"robot_body_names", unicode_strings(bodies)},
          {"robot_qpos", array(audit.qpos, "<f8", {audit.qpos.size()})},
          {"robot_xml", unicode_scalar(text(args, "robot_xml"))},
          {"selected", array(selected, "|b1", {selected.size()})},
          {"source_scale",
           array(std::vector<double>{setup.options.scale}, "<f8", {})}};
      save_result_npz(path / "mapping.npz", mapping, true);
      BodySegments segments;
      segments.configure(config);
      auto groups = Value::object();
      for (auto &part : segments.segments()) {
        size_t count = 0, chosen = 0;
        std::map<std::string, size_t> targets;
        for (size_t i = 0; i < setup.parts.size(); ++i)
          if (setup.parts[i] == part.id) {
            ++count;
            chosen += selected[i];
            ++targets[bodies[i]];
          }
        auto group = Value::object(), target = Value::object();
        for (auto &[body, n] : targets)
          target.set(body, Value::integer(std::to_string(n)));
        group.set("part_id", Value::integer(std::to_string(part.id)));
        group.set("slots", Value::integer(std::to_string(count)));
        group.set("selected_slots", Value::integer(std::to_string(chosen)));
        group.set("target_bodies", target);
        groups.set(part.name, group);
      }
      auto report = Value::object();
      report.set("total_slots",
                 Value::integer(std::to_string(setup.parts.size())));
      report.set("selected_slots",
                 Value::integer(std::to_string(setup.selected.size())));
      report.set("groups", groups);
      report.set("maximum_region_projection_error_m",
                 Value::floating(audit.maximum_error));
      std::ofstream output(path / "mapping.json");
      if (!output)
        throw Error("OSError", "Could not write mapping audit");
      output << report.json();
    }
    log << "LOCAL_REGION_BINDINGS_OK max_error_m " << audit.maximum_error
              << "\n";
  }
  bool normals = text(args, "surface_normal_cost_mode") == "tpose_offset";
  auto reference =
      normals ? robot_reference_normals(m, config, slots, setup.model_type)
              : std::vector<Float3>{};
  BodyRuntime runtime(&log);
  bool streaming = !cached && batch_source && !full_source;
  if (!cached && !streaming) {
    arrays = build_smpl_full_features(
        runtime, text(args, "smplx_model_dir"), setup.motion, setup.frames,
        setup.reference, setup.faces, setup.binding, setup.parts,
        setup.selected, reference, setup.options);
  }
  if (!snapshot_path.empty() || snapshot) {
    auto vector3 = [](const std::vector<Float3> &v) {
      return array(v, "<f4", {v.size(), 3});
    };
    // Config contains defaults; also retain effective source options that may
    // have been overridden through workflow arguments.
    Value source_options = Value::object();
    for (const char *key : {"smplx_model_dir", "zero_source_finger_pose",
                            "slots_field", "source_ground_align", "mat_height",
                            "ground_contact_map_cost", "ground_contact_anchor_cost",
                            "ground_contact_map_snap_threshold", "self_contact_map_cost",
                            "self_contact_map_threshold", "self_contact_map_max_pairs",
                            "self_contact_map_mode", "self_contact_map_body_topk",
                            "surface_normal_cost_mode", "smplx_batch_size",
                            "smplx_batch_size_max", "smplx_batch_size_safety_factor",
                            "batch_size"})
      if (auto *option = args.find(key)) source_options.set(key, *option);
    Cache provenance{
        {"reference_cache_schema", array(std::vector<int32_t>{2}, "<i4", {1})},
        {"reference_source_sha256", unicode_scalar(motion_digest)},
        {"reference_assets_sha256", unicode_scalar(source_assets.manifest())},
        {"reference_robot_name", unicode_scalar(text(args, "robot_name"))},
        {"reference_config", unicode_scalar(config.json())},
        {"reference_source_options", unicode_scalar(source_options.json())},
        {"reference_geom_ids", array(slots.geom_ids, "<i4", {slots.geom_ids.size()})},
        {"reference_slot_positions", vector3(slots.positions)},
        {"reference_slot_normals", vector3(slots.normals)},
        {"reference_slot_root_points", vector3(slots.root_points)},
        {"reference_world_normals", vector3(reference)},
        {"reference_source_binding_faces", array(setup.binding.face_ids, "<i4", {setup.binding.face_ids.size()})},
        {"reference_source_binding_bary", vector3(setup.binding.bary)},
        {"reference_source_scale", array(std::vector<double>{setup.options.scale}, "<f8", {1})},
        {"reference_point_costs", array(setup.point_costs, "<f8", {setup.point_costs.size()})},
        {"reference_normal_costs", array(setup.normal_costs, "<f8", {setup.normal_costs.size()})}};
    if (setup.options.composite) {
      if (!setup.options.composite->state)
        throw Error("ValueError", "Missing composite racket reference binding");
      const auto &ids = setup.options.composite->state->slot_ids;
      provenance.emplace_back("reference_composite_ids", array(ids, "<i4", {ids.size()}));
    }
    if (snapshot) {
      for (auto &[key, expected] : provenance) {
        const auto &stored = field(key.c_str());
        if (stored.dtype != expected.dtype || stored.shape != expected.shape ||
            stored.fortran || stored.nbytes != expected.nbytes ||
            (stored.nbytes && std::memcmp(stored.data, expected.data, stored.nbytes)))
          throw Error("ValueError", "Incompatible reference source cache: " + key);
      }
      if (normals) {
        const auto &targets = field("normal_targets");
        if (targets.dtype != "<f4" || targets.fortran ||
            targets.shape != std::vector<size_t>{setup.frames.size(), slots.geom_ids.size(), 3})
          throw Error("ValueError", "Invalid reference cache normal_targets");
      }
    } else {
      // The full-source builder includes the version and source identity fields
      // used by normal cache readers alongside the resolved normal targets.
      // This records capture provenance. Consumers do not re-evaluate these
      // arrays on their own requested body device.
      arrays.emplace_back("reference_requested_body_device", unicode_scalar(setup.options.body.device));
      arrays.insert(arrays.end(), provenance.begin(), provenance.end());
      if (source_data_sha256(args) != motion_digest)
        throw Error("ValueError", "Source motion changed while capturing reference cache");
      source_assets.verify();
      save_reference_cache(snapshot_path, arrays);
      return;
    }
  }
  if (const char *audit = std::getenv("UMR_SOURCE_FEATURE_AUDIT")) {
    auto captured = arrays;
    captured.emplace_back("point_costs", array(setup.point_costs, "<f8",
                                               {setup.point_costs.size()}));
    captured.emplace_back("normal_costs", array(setup.normal_costs, "<f8",
                                                {setup.normal_costs.size()}));
    save_result_npz(audit, captured, false);
  }
  double stream_ground = streaming
                             ? estimate_smpl_stream_ground(
                                   runtime, text(args, "smplx_model_dir"),
                                   setup.motion, setup.frames, setup.options)
                             : 0.;
  float ground =
      streaming
          ? float(stream_ground)
          : array_tensor(field("ground_z")).reshape({-1})[0].item<float>();
  mj_resetData(m, d);
  std::vector<double> initial(d->qpos, d->qpos + m->nq);
  for (int q : prototype.joint_qpos)
    initial[q] = 0;
  initial = clamp_joint_ranges(m, initial, options.limits);
  std::optional<CollisionCache> self_cache, ground_cache;
  CollisionCache all;
  for (int g = 0; g < m->ngeom; ++g) {
    auto body = name(m, mjOBJ_BODY, m->geom_bodyid[g]),
         geom = name(m, mjOBJ_GEOM, g);
    auto label = lower(geom + " " + body);
    if (label.starts_with(' '))
      label.erase(label.begin());
    if (label.ends_with(' '))
      label.pop_back();
    all.labels.push_back(label);
    bool is_ground =
        body == "world" && (label.find("floor") != std::string::npos ||
                            label.find("ground") != std::string::npos ||
                            m->geom_type[g] == mjGEOM_PLANE);
    if (is_ground)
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
  std::optional<ObjectSource> object_source;
  std::unique_ptr<OwnedObjectCollision> object_collision;
  auto initialize_object_collision = [&](const ObjectSource *source) {
    std::lock_guard lock(model_initialization);
    return build_object_collision(xml, source, m, args, &log);
  };
  ObjectCollisionCache object_cache_view{};
  bool object_resolved = false;
  std::optional<ObjectSource> object_template;
  bool needs_object = options.object_cost > 0 || options.object_hard ||
                      options.object_penetration_cost > 0;
  auto body_contact_config =
      config_section(config_section(config, "solver"), "body_segment");
  auto contact_target = body_contact_config.find("object_contact_target");
  bool composite_contact = full_source && contact_target &&
                           contact_target->text == "composite_racket_slots";
  if (composite_contact &&
      (!setup.options.composite || !setup.options.composite->state))
    throw Error("ValueError", "composite_racket_slots object contact requires "
                              "composite_racket source binding");
  if ((needs_object || composite_contact) && !streaming) {
    auto points = array_tensor(field("source_slots")).contiguous();
    std::vector<Float3> source(points.numel() / 3);
    std::memcpy(source.data(), points.data_ptr<float>(),
                points.numel() * sizeof(float));
    bool racket = composite_contact;
    if (racket) {
      if (!setup.options.composite || !setup.options.composite->state)
        throw Error("ValueError", "composite_racket_slots object contact "
                                  "requires composite_racket source binding");
      auto &state = *setup.options.composite->state;
      std::map<int, int> counts;
      for (int id : state.slot_ids) {
        int geom = slots.geom_ids.at(id);
        if (geom < 0)
          throw Error("ValueError", "negative geometry id in racket binding");
        ++counts[geom];
      }
      int dominant = -1, maximum = -1;
      for (auto &[geom, count] : counts)
        if (count > maximum) {
          maximum = count;
          dominant = geom;
        }
      std::vector<int32_t> ids;
      for (int id : state.slot_ids)
        if (slots.geom_ids.at(id) == dominant)
          ids.push_back(id);
      object_source = composite_racket_contacts(
          source, points.size(1), ids, state,
          num(args, "object_contact_map_snap_threshold"));
    } else {
      object_source = load_object_source(args, root, setup.frames, source,
                                         points.size(1), setup.options.scale, &log);
      object_collision = initialize_object_collision(
          object_source ? &*object_source : nullptr);
    }
    if (object_collision)
      object_cache_view = object_collision->cache;
    options.object_cost = num(args, "object_contact_map_cost");
    options.object_hard = args.find("robot_object_hard_constraint")->truth();
    options.object_penetration_cost =
        num(args, "robot_object_penetration_soft_cost");
  }
  bool soma_source = setup.model_type == "soma" || setup.model_type == "nr_fbx";
  auto joint_index = [&](std::initializer_list<const char *> names,
                         int fallback) {
    for (auto name : names) {
      auto it =
          std::find(setup.joint_names.begin(), setup.joint_names.end(), name);
      if (it != setup.joint_names.end())
        return int(it - setup.joint_names.begin());
    }
    return fallback;
  };
  int root_joint = soma_source ? joint_index({"Hips", "Root"}, 0) : 0,
      left_joint = soma_source ? joint_index({"LeftLeg", "LeftShin"}, 0) : 1,
      right_joint = soma_source ? joint_index({"RightLeg", "RightShin"}, 0) : 2;
  std::unique_ptr<CachedFrameReader> reader;
  if (!streaming)
    reader = std::make_unique<CachedFrameReader>(
        arrays, prototype, reference, initial, normals,
        options.self_contact_cost > 0, root_joint, left_joint, right_joint,
        soma_source);
  size_t source_calls = 0, chunk_begin = 0, chunk_end = 0;
  auto read_frame = [&](size_t f) {
    if (!streaming) {
      auto frame = (*reader)(f);
      if (object_source)
        frame.object_contact = object_source->frame(f);
      return frame;
    }
    size_t n = setup.frames.size();
    bool reverse = source_calls >= n;
    size_t step =
        setup.options.chunk_frames > 0 ? size_t(setup.options.chunk_frames) : n;
    if (source_calls % n % step == 0) {
      std::vector<int32_t> frame_ids;
      if (!reverse) {
        chunk_begin = f;
        chunk_end = std::min(n, f + step);
        for (size_t i = chunk_begin; i < chunk_end; ++i)
          frame_ids.push_back(setup.frames[i]);
      } else {
        chunk_end = f + 1;
        chunk_begin = chunk_end > step ? chunk_end - step : 0;
        for (size_t i = chunk_end; i-- > chunk_begin;)
          frame_ids.push_back(setup.frames[i]);
      }
      auto opts = setup.options;
      opts.body.batch_size =
          std::min<int>(opts.body.batch_size, frame_ids.size());
      auto features = build_smpl_full_features(
          runtime, text(args, "smplx_model_dir"), setup.motion, frame_ids,
          setup.reference, setup.faces, setup.binding, setup.parts,
          setup.selected, reference, opts, stream_ground);
      if (needs_object) {
        auto entry =
            std::find_if(features.begin(), features.end(),
                         [](auto &v) { return v.first == "source_slots"; });
        if (entry == features.end())
          throw Error("KeyError", "source_slots");
        auto points = array_tensor(entry->second).contiguous();
        std::vector<Float3> source(points.numel() / 3);
        std::memcpy(source.data(), points.data_ptr<float>(),
                    points.numel() * sizeof(float));
        if (!object_resolved) {
          object_source =
              load_object_source(args, root, frame_ids, source, points.size(1),
                                 setup.options.scale, &log);
          object_resolved = true;
          if (object_source) {
            object_collision =
                initialize_object_collision(&*object_source);
            if (object_collision)
              object_cache_view = object_collision->cache;
            object_template = ObjectSource{object_source->metadata, {}};
            for (auto &entry : object_source->arrays)
              if (entry.first == "source_points_local" ||
                  entry.first == "retarget_points_local")
                object_template->arrays.push_back(entry);
          }
          options.object_cost = num(args, "object_contact_map_cost");
          options.object_hard =
              args.find("robot_object_hard_constraint")->truth();
          options.object_penetration_cost =
              num(args, "robot_object_penetration_soft_cost");
        } else if (object_template)
          object_source = object_source_from_template(
              args, *object_template, frame_ids, source, points.size(1),
              setup.options.scale);
      }
      reader = std::make_unique<CachedFrameReader>(
          std::move(features), prototype, reference, initial, normals,
          options.self_contact_cost > 0, root_joint, left_joint, right_joint,
          soma_source);
    }
    ++source_calls;
    auto local = reverse ? chunk_end - 1 - f : f - chunk_begin;
    auto frame = (*reader)(local);
    if (object_source)
      frame.object_contact = object_source->frame(local);
    return frame;
  };
  TrajectoryOptions settings;
  settings.frames = setup.frames.size();
  settings.initial_iterations = num(args, "pose_init_iters");
  auto mode = lower(text(args, "trajectory_warm_start_mode"));
  if (mode != "sequential" && mode != "bidirectional")
    throw Error("ValueError", "Unsupported trajectory warm start mode");
  settings.bidirectional = mode == "bidirectional";
  settings.continuity_cost =
      num(args, "trajectory_warm_start_bidirectional_continuity_cost");
  settings.switch_cost =
      num(args, "trajectory_warm_start_bidirectional_switch_cost");
  log << "[NativeRetarget] solving " << settings.frames << " frames\n"
            << std::flush;
  std::vector<double> trace_qpos, trace_cost;
  std::vector<int> trace_frames;
  std::vector<uint8_t> trace_reverse;
  size_t current_frame = 0;
  bool current_reverse = false;
  auto *trace_path = args.find("trajectory_trace");
  size_t completed_frames = 0;
  if (report_progress)
    log << "__HUMANOID_BATCH_PROGRESS__ 0 "
              << settings.frames * (settings.bidirectional ? 2 : 1)
              << std::endl;
  if (trace_path || report_progress)
    settings.observer = [&](size_t f, bool reverse, const FrameResult *solved) {
      current_frame = f;
      current_reverse = reverse;
      if (solved && report_progress) {
        ++completed_frames;
        log << "__HUMANOID_BATCH_PROGRESS__ " << completed_frames << " "
                  << settings.frames * (settings.bidirectional ? 2 : 1)
                  << std::endl;
      }
      if (solved && trace_path) {
        trace_qpos.insert(trace_qpos.end(), solved->qpos.begin(),
                          solved->qpos.end());
        trace_cost.push_back(solved->cost);
        trace_frames.push_back(f);
        trace_reverse.push_back(reverse);
      }
    };
  auto save_trace = [&](const std::string &error) {
    if (!trace_path)
      return;
    Cache trace{
        {"qpos", array(trace_qpos, "<f8", {trace_cost.size(), size_t(m->nq)})},
        {"cost", array(trace_cost, "<f8", {trace_cost.size()})},
        {"out_idx", array(trace_frames, "<i4", {trace_frames.size()})},
        {"reverse", array(trace_reverse, "|b1", {trace_reverse.size()})}};
    save_result_npz(trace_path->text, trace, false);
    auto status = Value::object();
    status.set("error", Value::string(error));
    status.set("completed", Value::integer(std::to_string(trace_cost.size())));
    status.set("frame", Value::integer(std::to_string(current_frame)));
    status.set("reverse", Value::logical(current_reverse));
    std::ofstream report(trace_path->text + ".json");
    report << status.json();
  };
  if (cancel)
    (*cancel)();
  if (hooks && hooks->on_compute_begin)
    hooks->on_compute_begin();
  TrajectoryResult result;
  try {
    result = solve_trajectory(m, d, slots, read_frame, options, settings,
                              self_cache ? &*self_cache : nullptr,
                              ground_cache ? &*ground_cache : nullptr,
                              needs_object ? &object_cache_view : nullptr);
  } catch (const std::exception &error) {
    save_trace(error.what());
    throw;
  }
  save_trace("");
  auto qpos = result.selected.qpos;
  if (lower(text(args, "trajectory_filter_mode")) == "lqr") {
    LqrOptions filter;
    filter.data = num(args, "trajectory_filter_data_cost");
    filter.velocity = num(args, "trajectory_filter_velocity_cost");
    filter.acceleration = num(args, "trajectory_filter_acceleration_cost");
    filter.jerk = num(args, "trajectory_filter_jerk_cost");
    filter.root_translation =
        args.find("trajectory_filter_root_translation")->truth();
    filter.anchor_start = num(args, "trajectory_filter_anchor_start_frames");
    filter.anchor_end = num(args, "trajectory_filter_anchor_end_frames");
    auto smoothed = profile_call("trajectory_filter", [&] {
      return lqr_smooth(m, {qpos.begin(), qpos.end()}, settings.frames,
                        prototype.joint_qpos, options.limits, filter);
    });
    qpos.assign(smoothed.qpos.begin(), smoothed.qpos.end());
  }
  for (float value : qpos)
    if (!std::isfinite(value))
      throw Error("ValueError", "Refusing invalid trajectory output");
  if (hooks && hooks->on_compute_end)
    hooks->on_compute_end();
  float fps = setup.motion.fps / std::max(1, int(num(args, "stride")));
  Cache payload{
      {"qpos", array(qpos, "<f4", {settings.frames, size_t(m->nq)})},
      {"fps", array(std::vector<float>{fps}, "<f4", {1})},
      {"frame_ids", array(setup.frames, "<i4", {setup.frames.size()})},
      {"robot_xml", unicode_scalar(xml.string())},
      {"robot_name", unicode_scalar(text(args, "robot_name"))},
      {"robot_joint_names", object_string_array(joint_names)},
      {"source_data", unicode_scalar(text(args, "data"))},
      {"source_sequence_key", motion_sequence_key(setup.motion, setup.sequence_key)},
      {"source_format", unicode_scalar(setup.motion.source_format)},
      {"smpl_scale",
       array(std::vector<float>{float(setup.options.scale)}, "<f4", {1})},
      {"ground_z", array(std::vector<float>{ground}, "<f4", {1})},
      {"zero_source_finger_pose",
       array(std::vector<uint8_t>{uint8_t(
                 args.find("zero_source_finger_pose")->truth())},
             "|b1", {1})}};
  auto retarget = config_section(config, "retarget");
  auto *p = retarget.find("output_compression");
  auto compression = p ? p->text : "compressed";
  if (compression != "compressed" && compression != "stored")
    throw Error("ValueError",
                "output_compression must be compressed or stored");
  auto destination = text(args, "out");
  if (!destination.ends_with(".npz"))
    destination += ".npz";
  if (batch_source)
    publish_result_npz(destination, payload, compression == "compressed", cancel);
  else
    save_result_npz(destination, payload, compression == "compressed");
  log << "[NativeRetarget] saved " << destination << "\n";
}
} // namespace umr
