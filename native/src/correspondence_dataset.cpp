#include "umr/correspondence_dataset.hpp"
#include "umr/arguments.hpp"
#include "umr/motion.hpp"
#include "umr/nr_fbx.hpp"
#include "umr/numerics.hpp"
#include "umr/pickle.hpp"
#include "umr/soma_body.hpp"
#include "umr/soma_mhr_source.hpp"
#include "umr/source_setup.hpp"
#include "umr/training_surface.hpp"
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <openssl/sha.h>
#include <optional>
#include <regex>
#include <sstream>
extern "C" {
void dgesv_64_(const int64_t *, const int64_t *, double *, const int64_t *,
               int64_t *, double *, const int64_t *, int64_t *);
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
namespace {
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? v.boolean
                                       : std::stod(v.text);
}
double num(const Value &v, const char *k, double fallback) {
  auto *p = v.find(k);
  return p ? number(*p) : fallback;
}
std::string text(const Value &v, const char *k, std::string fallback = {}) {
  auto *p = v.find(k);
  return p ? p->text : fallback;
}
bool boolean(const Value *v, bool fallback) {
  return !v || v->kind == Value::Kind::Null ? fallback : v->truth();
}
std::vector<size_t> flatten_beta(const Value &v, std::vector<float> &out) {
  if (v.kind != Value::Kind::Array) {
    out.push_back(v.kind == Value::Kind::Null ? NAN : float(number(v)));
    return {};
  }
  std::vector<size_t> child_shape;
  for (size_t i = 0; i < v.items.size(); ++i) {
    auto shape = flatten_beta(v.items[i], out);
    if (i && shape != child_shape)
      throw Error("ValueError", "setting an array element with a sequence");
    child_shape = std::move(shape);
  }
  child_shape.insert(child_shape.begin(), v.items.size());
  return child_shape;
}
at::Tensor beta_array(const Value &v) {
  std::vector<float> b;
  if (v.kind != Value::Kind::Null)
    flatten_beta(v, b);
  b.resize(10, 0.f);
  return at::from_blob(b.data(), {10}, at::kFloat).clone();
}
} // namespace
CorrespondenceTemplate
correspondence_template_config(const Value &config,
                               const std::filesystem::path &root) {
  auto t = config_section(config, "smpl_template");
  CorrespondenceTemplate result{
      text(t, "type", "smplx"), text(t, "gender", "neutral"), {}, at::Tensor()};
  for (auto &c : result.gender)
    c = std::tolower(static_cast<unsigned char>(c));
  auto source = text(t, "source", "motion");
  bool use = boolean(t.find("use_betas"), true);
  if (use && source == "motion") {
    auto motion = config_section(config, "motion");
    auto path = resolve_path(text(motion, "data"), config, root);
    if (motion.find("data") && motion.find("data")->kind != Value::Kind::Null &&
        std::filesystem::exists(path)) {
      auto selection = select_smpl_motion(path, text(motion, "seq_key"),
                                          num(motion, "seq_index", 0));
      if (selection.second.model_type == "soma") {
        result.type = "soma";
        result.soma_sequence = selection.second.soma_sequence;
      }
      auto b =
          selection.second.betas.reshape({-1}).slice(0, 0, 10).to(at::kFloat);
      if (b.numel() < 10)
        b = at::constant_pad_nd(b, {0, 10 - b.numel()}, 0);
      bool zero = true;
      for (int i = 0; i < 10; ++i)
        zero &= std::abs(b.data_ptr<float>()[i]) <= 1e-8;
      if (!zero)
        result.betas = b;
      if (boolean(t.find("use_gender"), true))
        result.gender = selection.second.gender;
    }
  } else if (use && (source == "manual" || source == "config")) {
    auto *p = t.find("betas");
    if (!p)
      p = t.find("beta");
    if (p && p->kind != Value::Kind::Null)
      result.betas = beta_array(*p);
  } else if (use && t.find("betas"))
    result.betas = beta_array(*t.find("betas"));
  result.name = text(t, "name");
  if (result.name.empty() || result.name == "auto") {
    result.name =
        result.type == "soma" ? "soma" : result.type + "_" + result.gender;
    if (result.soma_sequence)
      if (auto *p = result.soma_sequence->metadata.find("soma_template_name"))
        result.name = p->text;
    if (result.betas.defined()) {
      unsigned char digest[SHA_DIGEST_LENGTH];
      SHA1(reinterpret_cast<unsigned char *>(result.betas.data_ptr<float>()),
           40, digest);
      std::ostringstream out;
      for (auto b : digest)
        out << std::hex << std::setw(2) << std::setfill('0') << int(b);
      result.name += "_betas_" + out.str().substr(0, 10);
    }
  }
  return result;
}
namespace {
struct Sample {
  std::string name, center;
  at::Tensor points, vertices, faces, ids, offset, betas;
};
at::Tensor vector_points(const std::vector<Float3> &v) {
  return at::from_blob(const_cast<Float3 *>(v.data()), {int64_t(v.size()), 3},
                       at::kFloat)
      .clone();
}
at::Tensor vector_faces(const std::vector<Face> &v) {
  return at::from_blob(const_cast<Face *>(v.data()), {int64_t(v.size()), 3},
                       at::kInt)
      .clone();
}
Sample nr_sample(const Value &config, const std::filesystem::path &root,
                 const SurfaceSamplingOptions &options,
                 const std::string &center, double ratio,
                 const std::string &name) {
  auto motion = config_section(config, "motion");
  auto chosen =
      select_smpl_motion(resolve_path(text(motion, "data"), config, root),
                         text(motion, "seq_key"), num(motion, "seq_index", 0));
  if (!chosen.second.nr_sequence)
    throw Error("ValueError", "NR FBX correspondence requires motion.data to "
                              "point to an NR dataset root");
  auto data = load_nr_fbx(chosen.second.nr_sequence->fbx_path);
  std::map<std::string, Array> fields(data.begin(), data.end());
  Sample sample;
  sample.name = name;
  sample.center = center;
  sample.vertices = array_tensor(fields.at("template_vertices_world")) * .01f;
  sample.faces = array_tensor(fields.at("faces"));
  sample.offset = at::zeros({3}, at::kFloat);
  if (center == "bbox_ratio") {
    auto low = std::get<0>(sample.vertices.min(0)),
         high = std::get<0>(sample.vertices.max(0));
    sample.offset = .5 * (low + high);
    sample.offset.data_ptr<float>()[1] =
        double(low.data_ptr<float>()[1]) +
        ratio * double(high.data_ptr<float>()[1] - low.data_ptr<float>()[1]);
    std::ostringstream label;
    label << "bbox_ratio_" << std::fixed << std::setprecision(6) << ratio;
    sample.center = label.str();
  } else if (center != "model_origin") {
    auto &array = fields.at("bone_match_names");
    auto names = decode_pickle(
        std::vector<std::byte>(array.data, array.data + array.nbytes));
    std::string target = center == "spine1" ? "Spine1" : "Hips";
    int joint = -1;
    for (size_t i = 0; i < names->items.size(); ++i)
      if (names->items[i]->text == target) {
        joint = i;
        break;
      }
    if (joint < 0)
      throw Error("ValueError", "NR FBX has no '" + target +
                                    "' joint for center_mode='" + center + "'");
    sample.offset = array_tensor(fields.at("bone_rest_world_matrices"))[joint]
                        .slice(0, 0, 3)
                        .select(1, 3)
                        .contiguous() *
                    .01f;
  }
  auto centered = (sample.vertices - sample.offset.unsqueeze(0)).contiguous();
  std::vector<Float3> vertices(centered.size(0));
  std::memcpy(vertices.data(), centered.data_ptr<float>(),
              vertices.size() * sizeof(Float3));
  auto unique = vertices;
  std::sort(unique.begin(), unique.end());
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  std::vector<int> inverse;
  for (auto &v : vertices)
    inverse.push_back(std::lower_bound(unique.begin(), unique.end(), v) -
                      unique.begin());
  std::vector<Face> faces;
  auto original = sample.faces.contiguous();
  for (int64_t i = 0; i < original.size(0); ++i) {
    Face f;
    for (int k = 0; k < 3; ++k)
      f[k] = inverse.at(original.data_ptr<int32_t>()[i * 3 + k]);
    if (f[0] != f[1] && f[1] != f[2] && f[2] != f[0])
      faces.push_back(f);
  }
  if (faces.empty())
    throw Error("ValueError", "NR FBX mesh has no nondegenerate faces after "
                              "welding duplicate vertices");
  sample.vertices = vector_points(unique);
  sample.faces = vector_faces(faces);
  auto sampled =
      sample_training_surface(sample.vertices, sample.faces, options);
  sample.points = sampled.first;
  sample.ids = sampled.second;
  sample.betas = at::empty({0}, at::kFloat);
  return sample;
}
std::optional<Sample> human_sample(const Value &spec, const std::string &gender,
                                   const SurfaceSamplingOptions &options,
                                   const std::string &center, double ratio,
                                   const Value &config,
                                   const std::filesystem::path &root,
                                   const SomaRaw *soma_sequence = nullptr) {
  auto type = text(spec, "type", "smplx");
  if (type != "smplx" && type != "soma" && type != "smpl" && type != "smplh")
    throw Error("ValueError",
                "Native correspondence model path pending: " + type);
  auto path = resolve_path(
      text(spec, "dir", text(config, (type + "_model_dir").c_str(), "smpl")),
      config, root);
  auto *beta = spec.find("betas");
  auto b = beta && beta->kind != Value::Kind::Null
               ? beta_array(*beta)
               : at::zeros({10}, at::kFloat);
  at::NoGradGuard guard;
  BodyOutput body;
  Sample sample;
  std::vector<std::string> soma_names;
  if (type == "soma") {
    auto soma = soma_sequence
                    ? soma_mhr_template(*soma_sequence, root)
                    : load_soma_bind_template(resolve_soma_assets(root));
    std::map<std::string, Array> a(soma.arrays.begin(), soma.arrays.end());
    sample.vertices = array_tensor(a.at("points")).clone();
    sample.faces = array_tensor(a.at("faces")).clone();
    auto transforms = array_tensor(a.at("t_pose_world"));
    body.joints =
        transforms.slice(1, 0, 3).select(2, 3).unsqueeze(0).contiguous();
    for (auto &name : soma.metadata.find("joint_short_names")->items)
      soma_names.push_back(name.text);
  } else
    try {
      SmplxModel model(path, at::kCPU, gender, type);
      if (!beta || beta->kind == Value::Kind::Null)
        b = at::zeros({model.num_betas()}, at::kFloat);
      body = model.forward(b.unsqueeze(0), at::zeros({1, 66}, at::kFloat),
                           at::zeros({1, 3}, at::kFloat));
      sample.vertices = body.vertices[0].contiguous();
      sample.faces = model.faces().to(at::kInt).cpu();
    } catch (const std::exception &error) {
      std::cout << "[Dataset] Skip " << type << "_" << gender << ": "
                << error.what() << "\n";
      return std::nullopt;
    }
  sample.offset = at::zeros({3}, at::kFloat);
  sample.center = center;
  if (center == "bbox_ratio") {
    auto low = std::get<0>(sample.vertices.min(0)),
         high = std::get<0>(sample.vertices.max(0));
    sample.offset = .5 * (low + high);
    auto *l = low.data_ptr<float>();
    auto *h = high.data_ptr<float>();
    sample.offset.data_ptr<float>()[1] =
        double(l[1]) + ratio * double(h[1] - l[1]);
    std::ostringstream s;
    s << "bbox_ratio_" << std::fixed << std::setprecision(6) << ratio;
    sample.center = s.str();
  } else if (center == "pelvis" || center == "spine1" ||
             (type == "soma" && center == "hips")) {
    int joint = center == "pelvis" ? 0 : 3;
    if (type == "soma") {
      joint = 0;
      for (auto name : std::vector<std::string>{
               center == "spine1" ? "Spine1" : "Hips", "Hips"}) {
        auto it = std::find(soma_names.begin(), soma_names.end(), name);
        if (it != soma_names.end()) {
          joint = it - soma_names.begin();
          break;
        }
      }
    }
    sample.offset = body.joints[0][joint].clone();
  } else if (center != "model_origin" && type != "soma")
    throw Error("KeyError", center);
  sample.vertices = sample.vertices - sample.offset.unsqueeze(0);
  auto sampled =
      sample_training_surface(sample.vertices, sample.faces, options);
  sample.points = sampled.first;
  sample.ids = sampled.second;
  sample.betas = type != "soma" && beta && beta->kind != Value::Kind::Null
                     ? b
                     : at::empty({0}, at::kFloat);
  sample.name = type == "soma" ? "soma" : type + "_" + gender;
  return sample;
}
Value sample_qpos(const Value &robot, const std::string &pose) {
  auto *p = robot.find(pose + "_qpos");
  if (!p || p->kind == Value::Kind::Null) {
    if (pose != "default" && pose != "none" && pose != "raw" && pose != "off")
      p = robot.find("tpose_qpos");
    else
      p = nullptr;
  }
  if (!p || p->kind == Value::Kind::Null)
    return Value::object();
  if (p->kind != Value::Kind::Object)
    throw Error("ValueError", "robot pose qpos must be an object");
  return *p;
}
Sample robot_sample(const Value &robot, const Value &qpos,
                    const std::string &pose, const std::filesystem::path &xml,
                    const std::string &center, const SurfaceSamplingOptions &o,
                    const std::filesystem::path &root) {
  char error[4096];
  std::ifstream input(xml);
  if (!input)
    throw Error("FileNotFoundError", xml.string());
  std::string raw((std::istreambuf_iterator<char>(input)), {});
  const std::regex absolute_assets(R"(/[^"'<>\s]*/assets/)");
  auto rewritten = std::regex_replace(raw, absolute_assets,
                                      (root / "assets").string() + "/");
  mjVFS vfs;
  mj_defaultVFS(&vfs);
  struct VfsGuard {
    mjVFS *v;
    ~VfsGuard() { mj_deleteVFS(v); }
  } vfs_guard{&vfs};
  bool inline_xml = rewritten != raw;
  if (inline_xml && mj_addBufferVFS(&vfs, "__umr_dataset_inline__.xml",
                                    rewritten.data(), rewritten.size()) != 0)
    throw Error("ValueError", "Cannot create inline MuJoCo XML");
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(inline_xml ? "__umr_dataset_inline__.xml" : xml.c_str(),
                 inline_xml ? &vfs : nullptr, error, sizeof(error)),
      mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(
      mj_makeData(model.get()), mj_deleteData);
  auto reset = text(robot, "reset_key");
  if (reset.empty())
    mj_resetData(model.get(), data.get());
  else {
    int id = mj_name2id(model.get(), mjOBJ_KEY, reset.c_str());
    if (id < 0)
      throw Error("ValueError", "Keyframe not found: " + reset);
    mj_resetDataKeyframe(model.get(), data.get(), id);
  }
  if (pose != "default" && pose != "none" && pose != "raw" && pose != "off") {
    for (auto &[name, value] : qpos.entries) {
      int id = mj_name2id(model.get(), mjOBJ_JOINT, name.c_str());
      if (id >= 0)
        data->qpos[model->jnt_qposadr[id]] = number(value);
    }
    auto mimic = config_section(robot, "mimic_qpos");
    for (auto &[name, spec] : mimic.entries) {
      std::string source;
      double multiplier = 1.;
      if (spec.kind == Value::Kind::Object) {
        source = text(spec, "source");
        multiplier = num(spec, "multiplier", 1.);
      } else if (spec.kind == Value::Kind::Array && spec.items.size() == 2) {
        source = spec.items[0].text;
        multiplier = number(spec.items[1]);
      }
      int a = mj_name2id(model.get(), mjOBJ_JOINT, name.c_str()),
          b = mj_name2id(model.get(), mjOBJ_JOINT, source.c_str());
      if (a >= 0 && b >= 0)
        data->qpos[model->jnt_qposadr[a]] =
            multiplier * data->qpos[model->jnt_qposadr[b]];
    }
  }
  mj_forward(model.get(), data.get());
  auto geoms = surface_geoms(model.get(), "auto");
  RootMesh mesh;
  if (center.starts_with("bbox_ratio_")) {
    double ratio = std::stod(center.substr(11));
    if (!(ratio >= 0 && ratio <= 1))
      throw Error("ValueError", "Bounding-box center ratio must be in [0, 1]");
    Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    size_t count = 0;
    for (int g : geoms) {
      auto local = geom_local_mesh(model.get(), g);
      std::vector<Vec3> v;
      for (auto p : local.vertices)
        v.push_back({p[0], p[1], p[2]});
      auto w = matmul({reinterpret_cast<double *>(v.data()), v.size(), 3, 3, 1},
                      {data->geom_xmat + g * 9, 3, 3, 1, 3});
      count += v.size();
      for (size_t i = 0; i < v.size(); ++i)
        for (int k = 0; k < 3; ++k) {
          double x = w[i * 3 + k] + data->geom_xpos[g * 3 + k];
          lo[k] = std::min(lo[k], x);
          hi[k] = std::max(hi[k], x);
        }
    }
    if (!count)
      throw Error("ValueError",
                  "Cannot resolve a bounding-box center from zero vertices");
    CenterFrame frame;
    for (int k = 0; k < 3; ++k)
      frame.position[k] = .5 * (lo[k] + hi[k]);
    frame.position[2] = lo[2] + ratio * (hi[2] - lo[2]);
    frame.rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    frame.label = center;
    mesh = collect_root_mesh_frame(model.get(), data.get(), geoms, frame);
  } else
    mesh = collect_root_mesh(model.get(), data.get(), geoms,
                             Value::string(center));
  Sample s;
  s.name = text(robot, "slot_name", text(robot, "name"));
  s.center = center;
  s.vertices = vector_points(mesh.mesh.vertices);
  s.faces = vector_faces(mesh.mesh.faces);
  if (boolean(robot.find("to_smpl_frame"), true))
    s.vertices = s.vertices.index_select(1, at::tensor({1, 2, 0}, at::kLong));
  auto sampled = sample_training_surface(s.vertices, s.faces, o);
  s.points = sampled.first;
  s.ids = sampled.second;
  s.offset = at::zeros({3}, at::kFloat);
  s.betas = at::empty({0}, at::kFloat);
  return s;
}
} // namespace
void build_character_correspondence_dataset(
    const Value &config, const std::filesystem::path &root,
    const std::filesystem::path &output) {
  auto corr = config_section(config, "correspondence"),
       dataset = config_section(corr, "dataset"),
       source = config_section(config, "source_character"),
       robot = robot_config(config);
  SurfaceSamplingOptions options;
  options.points = num(dataset, "num_points", 4096);
  options.seed = num(dataset, "seed", 0);
  options.oversample = num(dataset, "surface_oversample_ratio", 8);
  options.curvature_weight = num(dataset, "surface_curvature_weight", 0.);
  options.curvature_power = num(dataset, "surface_curvature_power", 1.);
  options.exterior = boolean(dataset.find("exterior_surface"), true);
  options.occlusion_distance = num(dataset, "exterior_occlusion_distance", .12);
  options.exterior_method = text(dataset, "exterior_method", "first_hit");
  options.ray_distance = num(dataset, "exterior_ray_distance", 0.);
  auto seed = options.seed;
  auto source_xml =
      resolve_path(text(source, "xml", text(robot, "xml")), config, root);
  auto source_name = text(
      source, "name", text(corr, "source_name", "mimickit_humanoid_character"));
  auto source_center =
      text(source, "point_cloud_center", text(robot, "point_cloud_center"));
  source.set("slot_name", Value::string(source_name));
  options.seed = seed + 1000;
  auto source_qpos = config_section(source, "tpose_qpos");
  auto a =
      robot_sample(source, source_qpos, text(source, "sample_pose", "tpose"),
                   source_xml, source_center, options, root);
  auto xml = resolve_path(text(robot, "xml"), config, root);
  auto center = text(robot, "point_cloud_center"),
       sample_center = text(robot, "sample_point_cloud_center", center);
  auto transform = config_section(robot, "frame_transform");
  auto *raw = transform.find("smpl_to_robot_root_matrix");
  auto matrix = at::eye(3, at::kFloat);
  if (raw && raw->kind != Value::Kind::Null) {
    if (raw->kind != Value::Kind::Array || raw->items.size() != 3)
      throw Error("ValueError", "frame transform matrix must be 3x3");
    for (int i = 0; i < 3; ++i) {
      if (raw->items[i].kind != Value::Kind::Array ||
          raw->items[i].items.size() != 3)
        throw Error("ValueError", "frame transform matrix must be 3x3");
      for (int j = 0; j < 3; ++j)
        matrix.data_ptr<float>()[i * 3 + j] = number(raw->items[i].items[j]);
    }
  }
  // NumPy linalg.inv promotes float32 to its double LAPACK loop, then casts
  // back.
  double lu[9], rhs[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      lu[j * 3 + i] = matrix.data_ptr<float>()[i * 3 + j];
  int64_t n = 3, nrhs = 3, pivots[3], info;
  dgesv_64_(&n, &nrhs, lu, &n, pivots, rhs, &n, &info);
  if (info)
    throw Error("LinAlgError", "Singular matrix");
  auto inverse = at::empty({3, 3}, at::kFloat);
  bool identity = true;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      float x = rhs[j * 3 + i];
      inverse.data_ptr<float>()[i * 3 + j] = x;
      identity &=
          std::abs(double(x) - (i == j ? 1. : 0.)) <= 1e-8 + 1e-5 * (i == j);
    }
  options.seed = seed + 9000;
  auto b = robot_sample(robot, sample_qpos(robot, "tpose"),
                        text(robot, "sample_pose", "tpose"), xml, sample_center,
                        options, root);
  if (!identity) {
    auto rotate = [&](at::Tensor v) {
      auto input = v.contiguous(), out = at::empty_like(input);
      if (v.dim() == 1)
        cblas_sgemv64_(101, 111, 3, 3, 1, inverse.data_ptr<float>(), 3,
                       input.data_ptr<float>(), 1, 0, out.data_ptr<float>(), 1);
      else if (v.size(0) == 1)
        cblas_sgemv64_(101, 111, 3, 3, 1, inverse.data_ptr<float>(), 3,
                       input.data_ptr<float>(), 1, 0, out.data_ptr<float>(), 1);
      else if (v.size(0))
        cblas_sgemm64_(101, 111, 112, v.size(0), 3, 3, 1,
                       input.data_ptr<float>(), 3, inverse.data_ptr<float>(), 3,
                       0, out.data_ptr<float>(), 3);
      return out;
    };
    b.points = rotate(b.points);
    b.vertices = rotate(b.vertices);
    b.offset = rotate(b.offset);
  }
  Cache fields;
  auto add = [&](const std::string &k, at::Tensor v) {
    fields.emplace_back(k, tensor_array(v));
  };
  auto str = [&](const char *k, const std::string &v) {
    fields.emplace_back(k, unicode_scalar(v));
  };
  auto integer = [&](const char *k, int64_t v) {
    add(k, at::scalar_tensor(v, at::kInt));
  };
  auto real = [&](const char *k, double v) {
    add(k, at::scalar_tensor(v, at::kFloat));
  };
  fields.emplace_back("names", unicode_strings({a.name, b.name}));
  add("points", at::stack({a.points, b.points}).to(at::kFloat));
  add("root_offsets", at::stack({a.offset, b.offset}).to(at::kFloat));
  fields.emplace_back("center_modes", unicode_strings({a.center, b.center}));
  integer("num_points", options.points);
  integer("seed", seed);
  integer("surface_oversample_ratio", options.oversample);
  real("surface_curvature_weight", options.curvature_weight);
  real("surface_curvature_power", options.curvature_power);
  fields.emplace_back(
      "robot_exterior_surface",
      make_array("|b1", {}, false, {std::byte(options.exterior)}));
  real("robot_exterior_occlusion_distance", options.occlusion_distance);
  str("robot_exterior_method", options.exterior_method);
  real("robot_exterior_ray_distance", options.ray_distance);
  str("correspondence_frame_name", text(corr, "frame_name"));
  str("source_character_name", source_name);
  str("source_character_xml", source_xml.string());
  str("source_character_point_cloud_center", source_center);
  fields.emplace_back(
      "source_character_to_smpl_frame",
      make_array("|b1", {1}, false,
                 {std::byte(boolean(source.find("to_smpl_frame"), true))}));
  str("custom_robot_name", b.name);
  str("custom_robot_xml", xml.string());
  str("custom_robot_point_cloud_center", sample_center);
  str("custom_robot_retarget_point_cloud_center", center);
  fields.emplace_back(
      "custom_robot_to_smpl_frame",
      make_array("|b1", {1}, false,
                 {std::byte(boolean(robot.find("to_smpl_frame"), true))}));
  add("custom_robot_frame_transform", matrix);
  add("custom_robot_root_to_correspondence_matrix", inverse);
  int index = 0;
  for (auto &s : {a, b}) {
    auto suffix = std::to_string(index++);
    add("mesh_vertices_" + suffix, s.vertices.to(at::kFloat));
    add("mesh_faces_" + suffix, s.faces.to(at::kInt));
    add("sample_face_ids_" + suffix, s.ids.to(at::kInt));
    add("betas_" + suffix, at::empty({0}, at::kFloat));
  }
  if (!output.parent_path().empty())
    std::filesystem::create_directories(output.parent_path());
  save_result_npz(output, fields, true);
  std::cout << "[CharacterPipeline] saved correspondence dataset: " << output
            << "\n";
}
void build_correspondence_dataset(const Value &config,
                                  const std::filesystem::path &root,
                                  const std::filesystem::path &output) {
  auto corr = config_section(config, "correspondence"),
       dataset = config_section(corr, "dataset"), robot = robot_config(config);
  auto t = correspondence_template_config(config, root);
  SurfaceSamplingOptions options;
  options.points = num(dataset, "num_points", 4096);
  options.seed = num(dataset, "seed", 0);
  options.oversample = num(dataset, "surface_oversample_ratio", 8);
  options.curvature_weight = num(dataset, "surface_curvature_weight", 0.);
  options.curvature_power = num(dataset, "surface_curvature_power", 1.);
  auto center = text(dataset, "smpl_center", "spine1");
  double ratio = num(dataset, "bbox_center_ratio", .45);
  auto base_seed = options.seed;
  Value specs = Value::array();
  if (auto *p = dataset.find("smpl_models"); p && p->kind != Value::Kind::Null)
    specs = *p;
  else {
    auto v = Value::object();
    v.set("type", Value::string("smplx"));
    v.set("dir", Value::string(text(config, "smplx_model_dir", "smpl")));
    specs.items.push_back(v);
  }
  if (specs.kind != Value::Kind::Array)
    throw Error("ValueError",
                "correspondence.dataset.smpl_models must be a list.");
  if (t.betas.defined()) {
    auto spec = Value::object(), genders = Value::array(),
         betas = Value::array();
    genders.items.push_back(Value::string(t.gender));
    for (int i = 0; i < 10; ++i)
      betas.items.push_back(Value::floating(t.betas.data_ptr<float>()[i]));
    spec.set("type", Value::string(t.type));
    spec.set("dir",
             Value::string(text(config, (t.type + "_model_dir").c_str(),
                                text(config, "smplx_model_dir", "smpl"))));
    spec.set("genders", genders);
    spec.set("betas", betas);
    spec.set("name", Value::string(t.name));
    specs.items = {spec};
  }
  std::shared_ptr<SomaRaw> template_soma_sequence;
  if (t.type == "soma") {
    auto template_config = config_section(config, "smpl_template");
    auto source = text(template_config, "source", "motion");
    if (source == "shape") {
      auto shape = template_config.find("soma_shape_params_path");
      if (!shape || shape->kind == Value::Kind::Null)
        throw Error("ValueError", "SOMA shape templates require "
                                  "smpl_template.soma_shape_params_path");
      auto path = resolve_path(shape->text, config, root);
      if (!std::filesystem::exists(path))
        throw Error("FileNotFoundError",
                    "SOMA shape parameters not found: " + path.string());
      template_soma_sequence = std::make_shared<SomaRaw>();
      auto &m = template_soma_sequence->metadata;
      m = Value::object();
      auto variant =
          text(template_config, "soma_shape_variant", "proportional");
      for (char &c : variant)
        c = std::tolower(static_cast<unsigned char>(c));
      m.set("source_format", Value::string("soma_bvh_boneseed_" + variant));
      m.set("soma_actor_id",
            Value::string(text(template_config, "soma_actor_id")));
      m.set("soma_template_name", Value::string(t.name));
      m.set("soma_shape_params_path", Value::string(path.string()));
      m.set("soma_lod",
            Value::string(text(template_config, "soma_lod", "mid")));
      m.set("soma_shape_variant", Value::string(variant));
      auto assets = text(template_config, "soma_assets_path");
      if (!assets.empty())
        m.set("soma_assets_path",
              Value::string(resolve_path(assets, config, root).string()));
      auto device = text(template_config, "soma_device");
      if (!device.empty())
        m.set("soma_device", Value::string(device));
    } else if (source == "motion" && t.soma_sequence &&
               t.soma_sequence->metadata.find("soma_shape_params_path") &&
               t.name == text(t.soma_sequence->metadata, "soma_template_name",
                              "soma"))
      template_soma_sequence = t.soma_sequence;
    auto spec = Value::object();
    spec.set("type", Value::string("soma"));
    spec.set("name", Value::string(t.name));
    specs.items = {spec};
  }
  // Original beta-specific spec omits the SOMA sequence, even for shape source.
  if (t.betas.defined())
    template_soma_sequence.reset();
  std::vector<Sample> samples;
  if (t.type == "nr_fbx" && !t.betas.defined()) {
    options.seed = base_seed + 1000;
    samples.push_back(nr_sample(config, root, options, center, ratio, t.name));
    specs.items.clear();
  }
  for (size_t i = 0; i < specs.items.size(); ++i) {
    auto &spec = specs.items[i];
    Value genders = Value::array();
    genders.items.push_back(Value::string("neutral"));
    if (auto *p = spec.find("genders"))
      genders = *p;
    for (size_t j = 0; j < genders.items.size(); ++j) {
      options.seed = base_seed + 1000 * (i + 1) + 100 * j;
      auto sample =
          human_sample(spec, genders.items[j].text, options, center, ratio,
                       config, root, template_soma_sequence.get());
      if (!sample)
        continue;
      auto name = text(spec, "name");
      if (!name.empty())
        sample->name = genders.items.size() == 1
                           ? name
                           : name + "_" + genders.items[j].text;
      samples.push_back(std::move(*sample));
    }
  }
  auto expected = text(corr, "smpl_name", "auto");
  if (expected == "auto")
    expected = t.name;
  if (std::none_of(samples.begin(), samples.end(),
                   [&](auto &s) { return s.name == expected; }))
    throw Error(
        "RuntimeError",
        "Required human template '" + expected +
            "' could not be built. "
            "Robot sampling was not started and no correspondence dataset "
            "was written. Check the configured SMPL/SMPL-X model path and "
            "template gender/betas.");
  auto pose = t.type == "soma" ? "tpose" : text(robot, "sample_pose", "tpose");
  auto qpos = sample_qpos(robot, pose);
  auto retarget_center = text(robot, "point_cloud_center"),
       robot_center = text(robot, "sample_point_cloud_center", retarget_center);
  auto xml = resolve_path(text(robot, "xml"), config, root);
  options.seed = base_seed + 9000;
  options.exterior = boolean(dataset.find("exterior_surface"), true);
  options.exterior_method = text(dataset, "exterior_method", "first_hit");
  options.occlusion_distance = num(dataset, "exterior_occlusion_distance", .12);
  options.ray_distance = num(dataset, "exterior_ray_distance", 0.);
  samples.push_back(
      robot_sample(robot, qpos, pose, xml, robot_center, options, root));
  Cache fields;
  auto add = [&](const std::string &key, at::Tensor v) {
    fields.emplace_back(key, tensor_array(v));
  };
  auto string = [&](const char *key, const std::string &v) {
    fields.emplace_back(key, unicode_scalar(v));
  };
  auto integer = [&](const char *key, int64_t v) {
    add(key, at::scalar_tensor(v, at::kInt));
  };
  auto real = [&](const char *key, double v) {
    add(key, at::scalar_tensor(v, at::kFloat));
  };
  std::vector<std::string> names, centers;
  std::vector<at::Tensor> points, offsets;
  for (auto &s : samples) {
    names.push_back(s.name);
    centers.push_back(s.center);
    points.push_back(s.points);
    offsets.push_back(s.offset);
  }
  fields.emplace_back("names", unicode_strings(names));
  add("points", at::stack(points));
  add("root_offsets", at::stack(offsets));
  fields.emplace_back("center_modes", unicode_strings(centers));
  integer("num_points", options.points);
  integer("seed", base_seed);
  integer("surface_oversample_ratio", options.oversample);
  real("surface_curvature_weight", options.curvature_weight);
  real("surface_curvature_power", options.curvature_power);
  real("bbox_center_ratio", ratio);
  fields.emplace_back(
      "robot_exterior_surface",
      make_array("|b1", {}, false, {std::byte(options.exterior)}));
  real("robot_exterior_occlusion_distance", options.occlusion_distance);
  string("robot_exterior_method", options.exterior_method);
  real("robot_exterior_ray_distance", options.ray_distance);
  string("custom_robot_name", samples.back().name);
  string("custom_robot_xml", xml.string());
  string("custom_robot_point_cloud_center", robot_center);
  string("custom_robot_retarget_point_cloud_center", retarget_center);
  string("custom_robot_root_body", robot_center);
  string("custom_robot_retarget_root_body", retarget_center);
  string("custom_robot_sample_pose", pose);
  std::vector<std::string> qnames;
  std::vector<float> qvalues;
  for (auto &[name, value] : qpos.entries) {
    qnames.push_back(name);
    qvalues.push_back(number(value));
  }
  fields.emplace_back("custom_robot_sample_qpos_names",
                      object_string_array(qnames));
  add("custom_robot_sample_qpos_values",
      at::from_blob(qvalues.data(), {int64_t(qvalues.size())}, at::kFloat)
          .clone());
  for (size_t i = 0; i < samples.size(); ++i) {
    auto &s = samples[i];
    auto suffix = std::to_string(i);
    add("mesh_vertices_" + suffix, s.vertices);
    add("mesh_faces_" + suffix, s.faces);
    add("sample_face_ids_" + suffix, s.ids);
    add("betas_" + suffix, s.betas);
  }
  std::filesystem::create_directories(output.parent_path());
  save_result_npz(output, fields, true);
}
void build_adapt_correspondence_dataset(const Value &config,
                                        const std::filesystem::path &root,
                                        const std::filesystem::path &output) {
  auto corr = config_section(config, "correspondence"),
       dataset = config_section(corr, "dataset"),
       adapt = config_section(config, "adapt"), robot = robot_config(config);
  auto load = [&](const char *key) {
    auto p = adapt.find(key);
    if (!p || p->kind == Value::Kind::Null)
      throw Error("FileNotFoundError", std::string("AdaPT missing ") + key);
    auto path = resolve_path(p->text, config, root);
    if (!std::filesystem::exists(path))
      throw Error("FileNotFoundError", path.string());
    return load_cache(path);
  };
  auto field = [](const Cache &c, const char *k) -> const Array & {
    for (auto &[key, v] : c)
      if (key == k)
        return v;
    throw Error("KeyError", k);
  };
  auto body = load("source_tpose_npz"), racket = load("racket_tpose_npz");
  auto body_vertices =
           array_tensor(field(body, "vertices_world")).to(at::kFloat),
       body_faces = array_tensor(field(body, "faces")).to(at::kInt),
       joints = array_tensor(field(body, "joints_world")).to(at::kFloat),
       racket_vertices =
           array_tensor(field(racket, "vertices_world")).to(at::kFloat),
       racket_faces = array_tensor(field(racket, "faces")).to(at::kInt);
  if (joints.size(0) <= 3)
    throw Error("IndexError", "AdaPT source T-pose has no spine1 joint");
  Sample source;
  source.name = text(adapt, "source_slot_name", "smplx_racket_tpose");
  source.center = "spine1";
  source.vertices =
      at::cat({body_vertices - joints[3], racket_vertices - joints[3]}, 0);
  source.faces = at::cat({body_faces, racket_faces + body_vertices.size(0)}, 0)
                     .to(at::kInt);
  source.offset = at::zeros({3}, at::kFloat);
  source.betas = at::empty({0}, at::kFloat);
  SurfaceSamplingOptions options;
  options.points = num(dataset, "num_points", 4096);
  options.seed = num(dataset, "seed", 0);
  options.oversample = num(dataset, "surface_oversample_ratio", 8);
  options.curvature_weight = num(dataset, "surface_curvature_weight", 0.);
  options.curvature_power = num(dataset, "surface_curvature_power", 1.);
  options.exterior = boolean(dataset.find("exterior_surface"), true);
  options.occlusion_distance = num(dataset, "exterior_occlusion_distance", .12);
  options.exterior_method = text(dataset, "exterior_method", "first_hit");
  options.ray_distance = num(dataset, "exterior_ray_distance", 0.);
  auto base_seed = options.seed;
  options.seed = base_seed + 1000;
  auto sampled =
      sample_training_surface(source.vertices, source.faces, options);
  source.points = sampled.first.to(at::kFloat);
  source.ids = sampled.second.to(at::kInt);
  int64_t source_count =
      (source.ids >= body_faces.size(0)).sum().item<int64_t>();
  auto type = text(config_section(config, "smpl_template"), "type", "smplx"),
       pose = type == "soma" ? "tpose" : text(robot, "sample_pose", "tpose");
  auto qpos = sample_qpos(robot, pose);
  auto center = text(robot, "point_cloud_center"),
       sample_center = text(robot, "sample_point_cloud_center", center);
  auto xml = resolve_path(text(robot, "xml"), config, root);
  options.seed = base_seed + 9000;
  auto target =
      robot_sample(robot, qpos, pose, xml, sample_center, options, root);
  char error[4096];
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  int64_t offset = 0;
  std::vector<int32_t> ranges;
  for (int geom : surface_geoms(model.get(), "auto")) {
    auto mesh = geom_local_mesh(model.get(), geom);
    const char *gn = mj_id2name(model.get(), mjOBJ_GEOM, geom);
    int mesh_id = model->geom_dataid[geom];
    const char *mn =
        mesh_id >= 0 ? mj_id2name(model.get(), mjOBJ_MESH, mesh_id) : nullptr;
    std::string names = std::string(gn ? gn : "") + " " + (mn ? mn : "");
    std::transform(names.begin(), names.end(), names.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    int64_t end = offset + mesh.faces.size();
    if (names.find("racket") != std::string::npos) {
      ranges.push_back(offset);
      ranges.push_back(end);
    }
    offset = end;
  }
  if (ranges.empty())
    throw Error("ValueError",
                "No racket geom or mesh found in " + xml.string());
  if (*std::max_element(ranges.begin(), ranges.end()) > target.faces.size(0))
    throw Error("ValueError",
                "Racket face range exceeds the merged robot mesh");
  auto mask = at::zeros_like(target.ids, at::kBool);
  for (size_t i = 0; i < ranges.size(); i += 2)
    mask |= (target.ids >= ranges[i]) & (target.ids < ranges[i + 1]);
  auto target_count = mask.sum().item<int64_t>();
  if (!target_count)
    throw Error("ValueError", "No robot samples landed on racket ranges");
  Cache fields;
  auto add = [&](const std::string &k, at::Tensor t) {
    fields.emplace_back(k, tensor_array(t));
  };
  auto str = [&](const char *k, const std::string &v) {
    fields.emplace_back(k, unicode_scalar(v));
  };
  auto integer = [&](const char *k, int64_t v) {
    add(k, at::scalar_tensor(v, at::kInt));
  };
  auto real = [&](const char *k, double v) {
    add(k, at::scalar_tensor(v, at::kFloat));
  };
  fields.emplace_back("names", unicode_strings({source.name, target.name}));
  add("points", at::stack({source.points, target.points}).to(at::kFloat));
  add("root_offsets", at::stack({source.offset, target.offset}).to(at::kFloat));
  fields.emplace_back("center_modes",
                      unicode_strings({source.center, target.center}));
  integer("num_points", options.points);
  integer("seed", base_seed);
  integer("surface_oversample_ratio", options.oversample);
  real("surface_curvature_weight", options.curvature_weight);
  real("surface_curvature_power", options.curvature_power);
  real("bbox_center_ratio", num(dataset, "bbox_center_ratio", .45));
  fields.emplace_back(
      "robot_exterior_surface",
      make_array("|b1", {}, false, {std::byte(options.exterior)}));
  real("robot_exterior_occlusion_distance", options.occlusion_distance);
  str("robot_exterior_method", options.exterior_method);
  real("robot_exterior_ray_distance", options.ray_distance);
  str("custom_robot_name", target.name);
  str("custom_robot_xml", xml.string());
  for (auto k : {"custom_robot_point_cloud_center",
                 "custom_robot_retarget_point_cloud_center",
                 "custom_robot_root_body", "custom_robot_retarget_root_body"})
    str(k, center);
  str("custom_robot_sample_pose", "tpose");
  auto recorded_qpos = sample_qpos(robot, "tpose");
  std::vector<std::string> names;
  std::vector<float> values;
  for (auto &[name, value] : recorded_qpos.entries) {
    names.push_back(name);
    values.push_back(number(value));
  }
  fields.emplace_back("custom_robot_sample_qpos_names",
                      object_string_array(names));
  add("custom_robot_sample_qpos_values",
      at::from_blob(values.data(), {int64_t(values.size())}, at::kFloat)
          .clone());
  integer("source_racket_sample_count", source_count);
  integer("robot_racket_sample_count", target_count);
  integer("source_racket_face_start", body_faces.size(0));
  add("robot_racket_face_ranges",
      at::from_blob(ranges.data(), {int64_t(ranges.size() / 2), 2}, at::kInt)
          .clone());
  std::vector<Sample> samples{source, target};
  for (size_t i = 0; i < samples.size(); ++i) {
    auto suffix = std::to_string(i);
    auto &s = samples[i];
    add("mesh_vertices_" + suffix, s.vertices.to(at::kFloat));
    add("mesh_faces_" + suffix, s.faces.to(at::kInt));
    add("sample_face_ids_" + suffix, s.ids.to(at::kInt));
    add("betas_" + suffix, s.betas.to(at::kFloat));
  }
  std::filesystem::create_directories(output.parent_path());
  save_result_npz(output, fields, true);
  std::cout << "[AdaPTCorr] saved " << output << "\n";
}
#include "umr/dataset_cli_impl.inc"
} // namespace umr
