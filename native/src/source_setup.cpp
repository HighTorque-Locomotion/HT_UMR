#include "umr/source_setup.hpp"
#include "umr/composite_racket.hpp"
#include "umr/config.hpp"
#include "umr/label_transfer.hpp"
#include "umr/local_regions.hpp"
#include "umr/nr_fbx.hpp"
#include "umr/nr_source.hpp"
#include "umr/pickle.hpp"
#include "umr/random.hpp"
#include "umr/shared_slots.hpp"
#include "umr/soma_body.hpp"
#include "umr/soma_mhr_source.hpp"
#include "umr/soma_wrap.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <openssl/sha.h>
#include <sstream>
namespace umr {
namespace {
double num(const Value &v) {
  if (v.kind == Value::Kind::Float)
    return v.real;
  if (v.kind == Value::Kind::Bool)
    return v.boolean;
  return std::stod(v.text);
}
double number(const Value &v, const char *k) { return num(*v.find(k)); }
std::string text(const Value &v, const char *k, std::string fallback = {}) {
  auto *p = v.find(k);
  return p ? p->text : fallback;
}
bool boolean(const Value *v, bool fallback) {
  if (!v || v->kind == Value::Kind::Null)
    return fallback;
  if (v->kind != Value::Kind::String)
    return v->truth();
  auto s = v->text;
  auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  s = a == std::string::npos ? "" : s.substr(a, b - a + 1);
  for (char &c : s)
    c = std::tolower(static_cast<unsigned char>(c));
  return s != "0" && s != "false" && s != "no" && s != "off" && !s.empty();
}
template <class T> std::vector<T> values(const Array &a) {
  std::vector<T> v(a.nbytes / sizeof(T));
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
at::Tensor betas(const Value &v) {
  std::vector<float> data;
  for (auto &x : v.items)
    data.push_back(static_cast<float>(num(x)));
  data.resize(10, 0);
  return at::from_blob(data.data(), {10}, at::kFloat).clone();
}
at::Tensor coerce(at::Tensor t) {
  t = t.reshape({-1}).slice(0, 0, 10);
  if (t.numel() < 10)
    t = at::constant_pad_nd(t, {0, 10 - t.numel()}, 0);
  return t;
}
std::pair<std::vector<Float3>, std::vector<Float3>>
zero_model(SmplxModel &model, at::Tensor beta) {
  auto out = model.forward(beta.unsqueeze(0), at::zeros({1, 66}, at::kFloat),
                           at::zeros({1, 3}, at::kFloat));
  return {values<Float3>(tensor_array(out.vertices)),
          values<Float3>(tensor_array(out.joints))};
}
} // namespace
SmplSourceSetup prepare_smpl_source(Value &args,
                                    const std::filesystem::path &root,
                                    SourceAssetObserver *observed) {
  namespace fs = std::filesystem;
  SmplSourceSetup out;
  fs::path path = text(args, "data");
  auto selection = select_smpl_motion(path, text(args, "seq_key"),
                                      number(args, "seq_index"));
  out.sequence_key = std::move(selection.first);
  out.motion = std::move(selection.second);
  out.frames = slice_frames(motion_frame_count(out.motion), number(args, "start"),
                            number(args, "end"), number(args, "stride"),
                            number(args, "max_frames"));
  // Python allocates the missing translation after slicing pose, then indexes
  // that short zero array with the original IDs (including its error behavior).
  if (out.motion.translation_defaulted) {
    out.motion.translation = at::zeros({static_cast<int64_t>(out.frames.size()), 3}, at::kFloat);
    for (auto frame : out.frames)
      if (frame < -static_cast<int64_t>(out.frames.size()) || frame >= static_cast<int64_t>(out.frames.size()))
        throw Error("IndexError", "motion translation frame index out of bounds");
  }
  auto &config = *args.find("config_data");
  auto template_cfg = config_section(config, "smpl_template");
  auto source = text(template_cfg, "source", "motion"),
       type = text(template_cfg, "type", "smplx"),
       gender = text(template_cfg, "gender", out.motion.gender);
  for (char &c : gender)
    c = std::tolower(static_cast<unsigned char>(c));
  std::vector<Float3> vertices, joints;
  bool soma = out.motion.model_type == "soma",
       nr = bool(out.motion.nr_sequence);
  bool nr_legacy = nr && args.find("native_batch_source") &&
                   args.find("native_batch_source")->truth();
  if (nr) {
    out.model_type = "nr_fbx";
    auto &sequence = *out.motion.nr_sequence;
    sequence.asset = std::make_shared<Cache>(load_nr_fbx(sequence.fbx_path));
    sequence.bvh = std::make_shared<NrBvh>(read_nr_bvh(sequence.bvh_path));
    std::map<std::string, Array> fields(sequence.asset->begin(),
                                        sequence.asset->end());
    vertices = values<Float3>(fields.at("template_vertices_world"));
    for (auto &p : vertices)
      for (auto &x : p)
        x *= .01f;
    auto transforms =
        values<std::array<float, 16>>(fields.at("bone_rest_world_matrices"));
    for (auto &m : transforms)
      joints.push_back({m[3] * .01f, m[7] * .01f, m[11] * .01f});
    out.faces = values<Face>(fields.at("faces"));
    auto &names = fields.at("bone_match_names");
    auto decoded = decode_pickle(
        std::vector<std::byte>(names.data, names.data + names.nbytes));
    for (auto &name : decoded->items)
      out.joint_names.push_back(name->text);
    out.template_name = text(template_cfg, "name");
    if (out.template_name.empty() || out.template_name == "auto")
      out.template_name = type + "_" + gender;
    out.template_vertices = vertices;
    out.template_joints = joints;
  } else if (soma) {
    out.model_type = "soma";
    out.motion.zero_fingers = args.find("zero_source_finger_pose")->truth();
    auto sequence_name =
        text(out.motion.soma_sequence->metadata, "soma_template_name", "soma");
    auto template_name = text(template_cfg, "name");
    if (template_name.empty() || template_name == "auto")
      template_name =
          source == "motion" && boolean(template_cfg.find("use_betas"), true)
              ? sequence_name
              : "soma";
    const bool has_identity =
        out.motion.soma_sequence->metadata.find("soma_shape_params_path") != nullptr;
    if (has_identity && observed)
      throw Error("ValueError",
                  "Reference source cache does not support SOMA MHR identity sources");
    if (source == "motion" && template_name == sequence_name && has_identity) {
      out.motion.soma_template =
          std::make_shared<SomaRaw>(soma_mhr_template(*out.motion.soma_sequence, root));
    } else {
      const auto assets = resolve_soma_assets(root);
      if (observed)
        observed->file(assets / "SOMA_neutral.npz");
      out.motion.soma_template = std::make_shared<SomaRaw>(load_soma_bind_template(assets));
    }
    auto &body = *out.motion.soma_template;
    std::map<std::string, Array> fields(body.arrays.begin(), body.arrays.end());
    vertices = values<Float3>(fields.at("points"));
    out.faces = values<Face>(fields.at("faces"));
    auto transforms = array_tensor(fields.at("t_pose_world")).contiguous();
    for (int64_t i = 0; i < transforms.size(0); ++i) {
      auto p = transforms.data_ptr<float>() + i * 16;
      joints.push_back({p[3], p[7], p[11]});
    }
    for (auto &name : body.metadata.find("joint_short_names")->items)
      out.joint_names.push_back(name.text);
    out.template_name = template_name;
    out.template_vertices = vertices;
    out.template_joints = joints;
  } else {
    // The original retarget entrypoint always uses SMPL-X here, even when
    // template.type is smpl/smplh. Dataset construction has separate dispatch.
    at::Tensor beta;
    bool use_betas = boolean(template_cfg.find("use_betas"), true),
         use_gender = boolean(template_cfg.find("use_gender"), true);
    if (use_betas && source == "motion") {
      beta = coerce(out.motion.betas);
      bool allzero = true;
      for (int i = 0; i < 10; ++i)
        allzero &= std::abs(beta.data_ptr<float>()[i]) <= 1e-8;
      if (allzero)
        beta = at::Tensor();
      if (use_gender)
        gender = out.motion.gender;
    } else if (use_betas && (source == "manual" || source == "config")) {
      auto *p = template_cfg.find("betas");
      if (!p)
        p = template_cfg.find("beta");
      if (p && p->kind != Value::Kind::Null)
        beta = betas(*p);
    }
    out.template_name = text(template_cfg, "name");
    if (out.template_name.empty() || out.template_name == "auto") {
      out.template_name = type + "_" + gender;
      if (beta.defined()) {
        unsigned char digest[SHA_DIGEST_LENGTH];
        SHA1(reinterpret_cast<unsigned char *>(beta.data_ptr<float>()), 40,
             digest);
        std::ostringstream hex;
        for (auto c : digest)
          hex << std::hex << std::setfill('0') << std::setw(2) << int(c);
        out.template_name += "_betas_" + hex.str().substr(0, 10);
      }
    }
    if (!beta.defined())
      beta = at::zeros({10}, at::kFloat);
    fs::path model_path = text(args, "smplx_model_dir");
    if (observed) {
      observed->smplx_model(model_path, gender);
      observed->smplx_model(model_path, out.motion.gender);
    }
    SmplxModel model(model_path, at::kCPU, gender);
    auto zero = zero_model(model, beta);
    vertices = std::move(zero.first);
    joints = std::move(zero.second);
    out.template_vertices = vertices;
    out.template_joints = joints;
    out.faces = values<Face>(tensor_array(model.faces().to(at::kInt)));
  }
  float low = vertices[0][1], high = low;
  for (auto &p : vertices) {
    low = std::min(low, p[1]);
    high = std::max(high, p[1]);
  }
  double human_height = number(args, "human_height");
  if (human_height <= 0) {
    human_height = double(high - low);
    if (out.motion.scale_mode == "local" || out.motion.scale_mode == "world")
      human_height *= out.motion.human_scale;
  }
  auto slot_name = text(args, "smpl_name");
  if (slot_name == "auto")
    slot_name = out.template_name;
  if (observed) observed->file(text(args, "slots"));
  auto slots =
      load_slots(text(args, "slots"), slot_name, text(args, "slots_field"));
  out.robot_slots = load_slots(text(args, "slots"), text(args, "robot_name"),
                               text(args, "slots_field"));
  double robot_height = number(args, "robot_height");
  if (robot_height <= 0) {
    auto points = out.robot_slots.points;
    if (text(args, "slots_field") != "target_points")
      try {
        points = load_slots(text(args, "slots"), out.robot_slots.name,
                            "target_points")
                     .points;
      } catch (const std::exception &) {
      }
    if (points.empty())
      throw Error("ValueError", "empty robot height points");
    Float3 lo = points[0], hi = lo;
    for (auto &p : points)
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], p[k]);
        hi[k] = std::max(hi[k], p[k]);
      }
    Float3 extent;
    for (int k = 0; k < 3; ++k)
      extent[k] = hi[k] - lo[k];
    robot_height = extent[1];
    if (!std::isfinite(robot_height) || robot_height <= 1e-8)
      robot_height = *std::max_element(extent.begin(), extent.end());
    if (!std::isfinite(robot_height) || robot_height <= 1e-8)
      throw Error("ValueError", "Could not infer robot height");
    args.set("robot_height", Value::floating(robot_height));
  }
  out.options.scale = robot_height / std::max(human_height, 1e-8);
  auto joint_index = [&](std::initializer_list<const char *> candidates,
                         int fallback = 0) {
    for (auto name : candidates) {
      auto it = std::find(out.joint_names.begin(), out.joint_names.end(), name);
      if (it != out.joint_names.end())
        return int(it - out.joint_names.begin());
    }
    return fallback;
  };
  auto centered = center_source_template(
      vertices, joints, slots.center_mode,
      (soma || nr) ? joint_index({"Hips", "Root"}) : 0,
      (soma || nr) ? joint_index({"Spine1", "Hips"}) : 3);
  out.reference = centered.vertices;
  if (auto transferred = transfer_shared_slots(
          config, root, text(args, "slots"), text(args, "slots_field"), slots,
          out.reference, out.faces, out.model_type,
          text(args, "smplx_model_dir"), number(args, "bind_nearest_vertex_k"), observed))
    slots.points = std::move(*transferred);
  if (slots.points.size() != out.robot_slots.points.size())
    throw Error("ValueError", "Source and robot slot counts differ");
  BodySegments segments;
  segments.configure(config);
  if (nr && !nr_legacy) {
    auto cfg = config_section(config_section(config, "solver"), "body_segment");
    int total = 0;
    for (auto &segment : segments.segments())
      total += segment.samples;
    int wanted = cfg.find("uniform_sample_slots")
                     ? int(num(*cfg.find("uniform_sample_slots")))
                     : total;
    wanted = std::min(int(slots.points.size()), std::max(1, wanted));
    if (wanted < int(slots.points.size())) {
      std::vector<std::array<double, 6>> pairs(slots.points.size());
      for (int side = 0; side < 2; ++side) {
        auto &points = side ? out.robot_slots.points : slots.points;
        double low = points.front()[1], high = low;
        for (auto &p : points) {
          low = std::min(low, double(p[1]));
          high = std::max(high, double(p[1]));
        }
        double height = std::max(high - low, 1e-8);
        for (size_t i = 0; i < points.size(); ++i)
          for (int k = 0; k < 3; ++k)
            pairs[i][side * 3 + k] = double(points[i][k]) / height;
      }
      Pcg64 rng(uint64_t(number(args, "seed")));
      std::vector<int> chosen{int(rng.bounded(pairs.size() - 1))};
      std::vector<double> distances(pairs.size(), INFINITY);
      while (int(chosen.size()) < wanted) {
        for (size_t i = 0; i < pairs.size(); ++i) {
          double d = 0.;
          for (int k = 0; k < 6; ++k) {
            double x = pairs[i][k] - pairs[chosen.back()][k];
            d += x * x;
          }
          distances[i] = std::min(distances[i], d);
        }
        chosen.push_back(std::max_element(distances.begin(), distances.end()) -
                         distances.begin());
      }
      std::sort(chosen.begin(), chosen.end());
      for (auto *points : {&slots.points, &out.robot_slots.points}) {
        std::vector<Float3> subset;
        for (int i : chosen)
          subset.push_back(points->at(i));
        *points = std::move(subset);
      }
    }
  }
  out.binding = bind_points_to_mesh(slots.points, out.reference, out.faces,
                                    number(args, "bind_nearest_vertex_k"));
  auto face_parts = [&]() {
    std::vector<fs::path> mapping_candidates{
        root / "visualizations/smplx_55_to_17_body_segments.json",
        root.parent_path() /
            "visualizations/smplx_55_to_17_body_segments.json"};
    fs::path mapping;
    for (auto &p : mapping_candidates)
      if (fs::exists(p)) {
        mapping = p;
        break;
      }
    std::vector<fs::path> seg_candidates{
        root / "smplx_parts_segm.pkl", root / "assets/smplx_parts_segm.pkl",
        root.parent_path() / "visualizations/smplx_parts_segm.pkl"};
    fs::path segmentation;
    for (auto &p : seg_candidates)
      if (fs::exists(p)) {
        segmentation = p;
        break;
      }
    if (segmentation.empty())
      throw Error("FileNotFoundError", "Could not find SMPL-X segmentation");
    if (observed) {
      observed->file(segmentation);
      if (!mapping.empty())
        observed->file(mapping);
    }
    return load_smplx_face_parts(segmentation, mapping);
  };
  if (soma) {
    try {
      auto wrap_directory = soma_wrap_assets(root);
      auto parts = face_parts();
      if (observed) {
        observed->file(wrap_directory / "base_body.obj");
        observed->file(wrap_directory / "SOMA_wrap.obj");
      }
      auto labels = soma_wrap_labels(wrap_directory, parts);
      if (vertices.size() != labels.vertices.size()) {
        auto neutral_path = resolve_soma_assets(root) / "SOMA_neutral.npz";
        if (observed)
          observed->file(neutral_path);
        auto neutral = load_cache_fields(neutral_path, {"lod_mid_to_low"});
        if (neutral.empty())
          throw Error("KeyError",
                      "SOMA_neutral.npz does not contain lod_mid_to_low");
        auto ids =
            array_tensor(neutral.front().second).to(at::kLong).contiguous();
        if (size_t(ids.numel()) != vertices.size())
          throw Error(
              "ValueError",
              "SOMA-SMPLX body segment transfer requires mid or low topology");
        std::vector<int> low;
        for (int64_t i = 0; i < ids.numel(); ++i) {
          auto id = ids.data_ptr<int64_t>()[i];
          if (id < 0)
            id += labels.vertices.size();
          if (id < 0 || size_t(id) >= labels.vertices.size())
            throw Error("IndexError", "SOMA low vertex index out of bounds");
          low.push_back(labels.vertices[id]);
        }
        labels.vertices = std::move(low);
      }
      out.parts = segments.label_slots(
          majority_face_labels(out.faces, labels.vertices), out.binding);
    } catch (const Error &error) {
      if (error.category != "FileNotFoundError")
        throw;
      out.parts = segments.label_soma_nearest(out.binding.points,
                                              centered.joints, out.joint_names);
    }
  } else if (nr_legacy) {
    auto labels = face_parts();
    int maximum = -1;
    for (auto &face : out.faces)
      for (int vertex : face)
        maximum = std::max(maximum, vertex);
    if (maximum + 1 == 10475 && out.faces.size() == labels.size()) {
      out.parts = segments.label_slots(labels, out.binding);
    } else {
      if (labels.size() != 20908)
        throw Error("ValueError",
                    "Expected SMPL-X 55-class segmentation faces=20908, got " +
                        std::to_string(labels.size()) + ".");
      auto path = root / "smpl/SMPLX_NEUTRAL.pkl";
      if (!fs::exists(path))
        throw Error("AssertionError",
                    "Path " + path.string() + " does not exist!");
      SmplxModel model(path, at::kCPU, "neutral");
      auto model_faces = values<Face>(tensor_array(model.faces().to(at::kInt)));
      if (model_faces.size() != labels.size())
        throw Error("ValueError",
                    "SMPL-X model faces=" + std::to_string(model_faces.size()) +
                        " does not match segmentation faces=" +
                        std::to_string(labels.size()) + ".");
      if (maximum + 1 > 10475)
        throw Error("ValueError",
                    "Template faces reference " + std::to_string(maximum + 1) +
                        " vertices, which is not compatible with SMPL (6890) "
                        "or SMPLX (10475) body segment labels.");
      std::vector<std::array<int, 18>> votes(10475);
      for (size_t i = 0; i < model_faces.size(); ++i)
        if (labels[i] > 0)
          for (int vertex : model_faces[i])
            ++votes.at(vertex).at(labels[i]);
      std::vector<int> vertex_labels;
      for (auto &vote : votes)
        vertex_labels.push_back(std::max_element(vote.begin(), vote.end()) -
                                vote.begin());
      if (maximum + 1 <= 6890)
        vertex_labels = load_smpl_transfer_labels(root, vertex_labels);
      out.parts = segments.label_slots(
          majority_face_labels(out.faces, vertex_labels), out.binding);
    }
  } else if (nr) {
    out.parts.assign(out.binding.face_ids.size(), 0);
  } else {
    out.parts = segments.label_slots(face_parts(), out.binding);
  }
  auto body_config =
      config_section(config_section(config, "solver"), "body_segment");
  auto composite_config = config_section(body_config, "composite_racket");
  auto enabled = composite_config.find("enabled"),
       full = args.find("native_full_source");
  if (enabled && enabled->truth() && full && full->truth()) {
    if (text(body_config, "module") != "retarget_body_segment_surface_adapt")
      throw Error("KeyError", "racket");
    auto input = std::make_shared<CompositeRacketInputs>();
    input->slots = slots.points;
    input->nearest_k = number(args, "bind_nearest_vertex_k");
    auto path = [&](const char *k) {
      auto p = composite_config.find(k);
      if (!p || p->kind == Value::Kind::Null)
        throw Error("ValueError",
                    "solver.body_segment.composite_racket requires "
                    "source_tpose_npz, tpose_npz, and trajectory_npz");
      return resolve_path(p->text, config, root);
    };
    input->source_tpose = path("source_tpose_npz");
    input->tpose = path("tpose_npz");
    input->trajectory = path("trajectory_npz");
    if (observed) {
      observed->file(input->source_tpose);
      observed->file(input->tpose);
      observed->file(input->trajectory);
    }
    std::vector<Float3> empty, empty_normals;
    auto tpose_normals = out.binding.normals;
    input->state = std::make_shared<CompositeRacket>(bind_composite_racket(
        input->slots, out.reference, out.faces, empty, empty_normals, out.parts,
        tpose_normals, {}, out.motion.output_up, 0., out.options.scale,
        input->source_tpose, input->tpose, input->trajectory,
        input->nearest_k));
    out.options.composite = input;
  }
  if (auto *prepared = args.find("local_region_prepared")) {
    auto regions = load_local_regions(fs::path(prepared->text) / "regions.npz");
    auto audit = calibrate_region_labels(out.parts, regions);
    if (auto *directory = args.find("local_region_audit_dir")) {
      std::ofstream output(fs::path(directory->text) /
                           "source_binding_audit.json");
      if (!output)
        throw Error("OSError", "Could not write source binding audit");
      output << audit.json();
    }
  }
  out.selected = segments.sample(out.parts, number(args, "seed"));
  out.point_costs = segments.costs(out.parts, false);
  out.normal_costs = segments.costs(out.parts, true);
  if (nr && !nr_legacy) {
    out.selected.resize(out.parts.size());
    std::iota(out.selected.begin(), out.selected.end(), 0);
    double pc = 0., nc = 0.;
    int total = 0;
    for (auto &segment : segments.segments()) {
      total += segment.samples;
      pc += segment.point_cost * segment.samples;
      nc += segment.normal_cost * segment.samples;
    }
    pc /= std::max(1, total);
    nc /= std::max(1, total);
    if (auto p = body_config.find("uniform_point_cost"))
      pc = num(*p);
    if (auto p = body_config.find("uniform_normal_cost"))
      nc = num(*p);
    out.point_costs.assign(out.parts.size(), pc);
    out.normal_costs.assign(out.parts.size(), nc);
    args.set("self_contact_map_cost", Value::floating(0.));
  }
  auto &o = out.options;
  o.nr_uniform = !nr_legacy;
  o.maximum_part = 0;
  for (const auto &segment : segments.segments())
    o.maximum_part = std::max(o.maximum_part, segment.id);
  if (soma || nr) {
    o.left_toe = joint_index({"LeftToeBase", "LeftFoot"});
    o.right_toe = joint_index({"RightToeBase", "RightFoot"});
  }
  o.chunk_frames = number(args, "stream_chunk_frames");
  o.body.batch_size = number(args, "batch_size");
  o.body.device = text(args, "smplx_device");
  o.body.requested_batch_size = number(args, "smplx_batch_size");
  o.body.max_batch_size = number(args, "smplx_batch_size_max");
  o.body.safety_factor = number(args, "smplx_batch_size_safety_factor");
  o.mat_height = number(args, "mat_height");
  auto alignment = text(args, "source_ground_align");
  o.ground_align = alignment != "none";
  if (auto *full = args.find("native_full_source"); full && full->truth()) {
    if (alignment == "none" || alignment == "raw" || alignment == "off" ||
        alignment == "false" || alignment == "0")
      o.ground_align = false;
    else if (alignment != "global_foot_joint")
      throw Error("ValueError",
                  "Unsupported source_ground_align='" + alignment + "'");
  }
  o.ground_contacts = number(args, "ground_contact_map_cost") > 0 ||
                      number(args, "ground_contact_anchor_cost") > 0;
  o.self_contacts = number(args, "self_contact_map_cost") > 0;
  o.normal_rotations = text(args, "surface_normal_cost_mode") == "tpose_offset";
  o.ground_snap = number(args, "ground_contact_map_snap_threshold");
  o.contact.threshold = number(args, "self_contact_map_threshold");
  o.contact.max_pairs = number(args, "self_contact_map_max_pairs");
  auto *modes = args.find("self_contact_map_mode");
  o.contact_modes.clear();
  if (modes->kind == Value::Kind::Array)
    for (auto &m : modes->items)
      o.contact_modes.push_back(m.text);
  else {
    o.contact_modes.push_back(modes->text);
  }
  auto *topk = args.find("self_contact_map_body_topk");
  Value parsed =
      topk->kind == Value::Kind::String ? parse_json(topk->text) : *topk;
  if (auto *d = parsed.find("default"))
    o.contact.default_topk = num(*d);
  else if (auto *d = parsed.find("*"))
    o.contact.default_topk = num(*d);
  for (auto &[name, value] : parsed.entries)
    for (auto &s : segments.segments())
      if (s.name == name)
        o.contact.topk[s.id] = num(value);
  std::vector<std::byte> version(4);
  int32_t one = 1;
  std::memcpy(version.data(), &one, 4);
  o.metadata = {
      {"version", make_array("<i4", {1}, false, std::move(version))},
      {"source_data", unicode_scalar(fs::weakly_canonical(path).string())},
      {"source_sequence_key", motion_sequence_key(out.motion, out.sequence_key)},
      {"template_name", unicode_scalar(out.template_name)},
      {"slots_path",
       unicode_scalar(fs::weakly_canonical(text(args, "slots")).string())}};
  return out;
}
} // namespace umr
