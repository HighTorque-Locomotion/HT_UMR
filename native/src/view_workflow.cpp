#include "umr/view_workflow.hpp"
#include "umr/process.hpp"
namespace umr {
Value parse_view_arguments(const std::vector<std::string> &args,
                           const std::filesystem::path &root) {
  static const char *schema =
#include "umr/view_argument_schema.inc"
      ;
  auto spec = parse_json(schema);
  for (auto &flag : spec.find("flags")->items)
    if (flag.find("dest")->text == "result")
      flag.set(
          "default",
          Value::string(
              (root / "output/pipluspro_retarget/smpl_motion_pipluspro.npz")
                  .string()));
  auto out = parse_schema_arguments(args, spec);
  return out;
}
} // namespace umr
#ifdef UMR_VIEW_RENDER
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include "umr/video_writer.hpp"
#include "umr/view_clip.hpp"
#include "umr/view_objects.hpp"
#include "umr/view_render.hpp"
#ifdef UMR_VIEW_PASSIVE
#include "umr/view_passive.hpp"
#endif
#ifdef UMR_VIEW_GLFW
#include "umr/view_glfw.hpp"
#endif
#include "umr/view_scene.hpp"
#ifdef UMR_VIEW_VISER
#include "umr/view_viser.hpp"
#include "umr/viser_result_scan.hpp"
#endif
#include <ATen/TensorIndexing.h>
#include <fstream>
#include <iostream>
#include <map>
#include <mujoco/mujoco.h>
#include <unistd.h>
namespace umr {
namespace {
double view_number(const Value &v, const char *key) {
  auto &x = *v.find(key);
  return x.kind == Value::Kind::Float ? x.real : std::stod(x.text);
}
struct ViewObjectTemp {
  std::filesystem::path path;
  ViewObjectTemp() {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "umr_view_objects_XXXXXX")
            .string();
    if (!mkdtemp(pattern.data()))
      throw Error("OSError", "Cannot create object temporary directory");
    path = pattern;
  }
  ~ViewObjectTemp() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};
struct ViewTemp {
  std::filesystem::path path;
  ~ViewTemp() {
    std::error_code ec;
    if (!path.empty())
      std::filesystem::remove(path, ec);
  }
};
struct ViewClipResources {
  ViewObjectTemp objects;
  ViewTemp xml;
};
} // namespace
PreparedViewClip prepare_view_clip(const Value &options,
                                   const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  fs::path result = options.find("result")->text;
  if (!fs::exists(result))
    throw Error("FileNotFoundError",
                "Result file not found: " + result.string());
  auto fields = load_cache(result);
  auto field = [&](const std::string &key) -> Array * {
    for (auto &[k, a] : fields)
      if (k == key)
        return &a;
    return nullptr;
  };
  auto *savedq = field("qpos");
  if (!savedq)
    throw Error("KeyError", "No qpos field found in " + result.string());
  auto q = array_tensor(*savedq).to(at::kDouble);
  if (q.dim() != 2)
    throw Error("ValueError", "qpos must be 2D");
  std::string lower = result.string();
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  auto stem = result.stem().string();
  std::transform(stem.begin(), stem.end(), stem.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  fs::path xml =
      root /
      (lower.find("h2_retarget") != std::string::npos || stem.ends_with("_h2")
           ? "assets/h2_description/H2_stl_mjcf.xml"
           : "assets/PiPlusPro/xml/PiPlusPro_S_12L10A2G2H1W_ZedMini.xml");
  if (auto *a = field("robot_xml"))
    xml = unicode_scalar_text(*a);
  if (options.find("robot_xml")->kind != Value::Kind::Null)
    xml = options.find("robot_xml")->text;
  xml = resolve_view_robot_xml(xml, root);
  if (!fs::exists(xml))
    throw Error("FileNotFoundError", "Robot XML not found: " + xml.string());
  int64_t start = std::max<int64_t>(0, view_number(options, "start"));
  int64_t end = view_number(options, "end") < 0
                    ? q.size(0)
                    : std::min<int64_t>(q.size(0), view_number(options, "end"));
  if (start >= end)
    throw Error("ValueError",
                "No frames selected: total=" + std::to_string(q.size(0)) +
                    ", start=" + std::to_string(start) +
                    ", end=" + std::to_string(end));
  auto ids = at::arange(start, end, at::kInt);
  q = q.index({at::indexing::Slice(start, end)}).contiguous();
  std::vector<int32_t> frame_ids(ids.data_ptr<int32_t>(),
                                 ids.data_ptr<int32_t>() + ids.numel());
  auto resources = std::make_shared<ViewClipResources>();
  auto objects = prepare_view_objects(fields, options, frame_ids, root,
                                      resources->objects.path);
  std::ifstream in(xml);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto normalized = normalize_view_scene_xml(text, xml, root, !objects.empty());
  for (auto &object : objects)
    normalized = insert_view_object_xml(normalized, object.xml);
  fs::path loadxml = xml;
  if (normalized != text) {
    std::string pattern = (root / ".retargetvis_XXXXXX.xml").string();
    int fd = mkstemps(pattern.data(), 4);
    if (fd < 0)
      throw Error("OSError", "Cannot create viewer XML temporary file");
    close(fd);
    resources->xml.path = pattern;
    loadxml = pattern;
    std::ofstream out(loadxml);
    out << normalized;
    out.close();
    if (!out)
      throw Error("OSError", "Cannot write viewer XML temporary file");
  }
  char error[2048]{};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(loadxml.c_str(), nullptr, error, sizeof(error)),
      mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  if (q.size(1) < model->nq) {
    if (objects.empty())
      throw Error("ValueError",
                  "qpos width " + std::to_string(q.size(1)) +
                      " is smaller than model.nq=" + std::to_string(model->nq));
    auto expanded = at::from_blob(model->qpos0, {model->nq}, at::kDouble)
                        .unsqueeze(0)
                        .repeat({q.size(0), 1});
    expanded.index({at::indexing::Slice(), at::indexing::Slice(0, q.size(1))})
        .copy_(q);
    q = expanded;
  } else if (q.size(1) > model->nq)
    q = q.index({at::indexing::Slice(), at::indexing::Slice(0, model->nq)})
            .contiguous();
  for (auto &object : objects) {
    int joint =
        mj_name2id(model.get(), mjOBJ_JOINT, object.xml.freejoint_name.c_str());
    if (object.xml.freejoint_name.empty())
      continue;
    if (joint < 0)
      throw Error("ValueError", "Cannot find source object freejoint: " +
                                    object.xml.freejoint_name);
    int address = model->jnt_qposadr[joint];
    for (auto &[key, a] : object.motion)
      if (key == "positions" || key == "quats_wxyz") {
        auto values = array_tensor(a).to(at::kDouble);
        int offset = key == "positions" ? 0 : 3;
        q.index({at::indexing::Slice(),
                 at::indexing::Slice(address + offset,
                                     address + offset + values.size(1))})
            .copy_(values);
      }
  }
  // Normalization can insert/remove world geoms and shift IDs. Match the
  // original viewer's name-based remap from the unpatched selected XML.
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> saved_model(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (saved_model) {
    std::map<std::string, int> by_name;
    for (int i = 0; i < model->ngeom; ++i)
      if (auto name = mj_id2name(model.get(), mjOBJ_GEOM, i))
        by_name[name] = i;
    for (const char *key :
         {"robot_contact_geom_ids", "robot_all_contact_geom_ids"}) {
      auto a = field(key);
      if (!a)
        continue;
      auto values =
          array_tensor(*a).to(at::kInt).reshape({-1}).clone().contiguous();
      auto p = values.data_ptr<int32_t>();
      for (int64_t i = 0; i < values.numel(); ++i) {
        int old = p[i];
        if (old < 0 || old >= saved_model->ngeom)
          continue;
        auto name = mj_id2name(saved_model.get(), mjOBJ_GEOM, old);
        if (name && by_name.contains(name))
          p[i] = by_name.at(name);
      }
      *a = tensor_array(values);
    }
  } else
    std::cerr << "[RetargetVis][RobotSlots][WARN] cannot load saved robot XML "
                 "for geom remap: "
              << error << '\n';
  auto overlays = prepare_view_overlays(fields, options, tensor_array(ids));
  if (const char *audit = std::getenv("UMR_VIEW_WORKFLOW_AUDIT")) {
    auto audit_fields = overlays;
    audit_fields.emplace_back("playback.qpos", tensor_array(q));
    auto add = [&](const char *key, void *data, std::vector<int64_t> shape,
                   at::ScalarType type) {
      audit_fields.emplace_back(
          key, tensor_array(at::from_blob(data, shape, type).clone()));
    };
    add("model.geom_pos", model->geom_pos, {model->ngeom, 3}, at::kDouble);
    add("model.geom_quat", model->geom_quat, {model->ngeom, 4}, at::kDouble);
    add("model.geom_size", model->geom_size, {model->ngeom, 3}, at::kDouble);
    add("model.geom_rgba", model->geom_rgba, {model->ngeom, 4}, at::kFloat);
    add("model.geom_type", model->geom_type, {model->ngeom}, at::kInt);
    add("model.geom_dataid", model->geom_dataid, {model->ngeom}, at::kInt);
    add("model.body_pos", model->body_pos, {model->nbody, 3}, at::kDouble);
    add("model.body_quat", model->body_quat, {model->nbody, 4}, at::kDouble);
    add("model.mesh_vert", model->mesh_vert, {model->nmeshvert, 3}, at::kFloat);
    add("model.mesh_face", model->mesh_face, {model->nmeshface, 3}, at::kInt);
    save_result_npz(audit, audit_fields, false);
  }
  double fps = 30.;
  if (auto *a = field("fps"))
    fps = array_tensor(*a).reshape({-1})[0].item<double>();
  if (view_number(options, "fps") > 0)
    fps = view_number(options, "fps");
  return {result, loadxml,          tensor_array(q), std::move(overlays),
          fps,    savedq->shape[0], resources};
}
void run_view_workflow(const Value &options,
                       const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  if (options.find("result_dir")->kind != Value::Kind::Null) {
    if (options.find("all")->truth())
      throw Error("ValueError", "--result-dir cannot be combined with --all.");
    if (options.find("viewer_backend")->text != "viser")
      throw Error(
          "ValueError",
          "--result-dir is available only with --viewer-backend viser.");
    if (options.find("record_video")->kind != Value::Kind::Null)
      throw Error("ValueError",
                  "--result-dir cannot be combined with --record-video.");
#ifdef UMR_VIEW_VISER
    if (options.find("dry_run")->truth()) {
      auto paths = scan_viser_result_files(options.find("result_dir")->text);
      std::cout << "[RetargetVis][Viser] folder="
                << options.find("result_dir")->text
                << ", results=" << paths.size() << '\n';
      for (auto &p : paths)
        std::cout << p.string() << '\n';
      return;
    }
    run_viser_result_folder(options, root, [&](const fs::path &path) {
      auto settings = options;
      settings.set("result", Value::string(fs::absolute(path).string()));
      return prepare_view_clip(settings, root);
    });
    return;
#else
    throw Error("RuntimeError", "Native Viser backend was not built");
#endif
  }
  if (options.find("all")->truth()) {
    run_all_view_workflow(options, root);
    return;
  }
  auto clip = prepare_view_clip(options, root);
  const auto &result = clip.path;
  const auto &loadxml = clip.xml;
  const auto &overlays = clip.overlays;
  auto q = array_tensor(clip.qpos);
  double fps = clip.fps;
  std::cout << "[RetargetVis] result=" << result << ", frames=" << q.size(0)
            << "/" << clip.total_frames << ", fps=" << fps << '\n';
  if (options.find("dry_run")->truth())
    return;
  if (options.find("record_video")->kind == Value::Kind::Null) {
#ifdef UMR_VIEW_VISER
    if (options.find("viewer_backend")->text == "viser") {
      run_viser_viewer(loadxml, tensor_array(q), options, overlays, fps, root);
      return;
    }
#endif
#ifdef UMR_VIEW_GLFW
    if (options.find("viewer_backend")->text == "glfw-ui") {
      run_glfw_viewer(loadxml, tensor_array(q), options, overlays, fps, root);
      return;
    }
#endif
#ifdef UMR_VIEW_PASSIVE
    if (options.find("viewer_backend")->text == "passive") {
      run_passive_viewer(loadxml, tensor_array(q), options, overlays, fps);
      return;
    }
#endif
    throw Error("RuntimeError",
                "Requested viewer backend is not enabled in this native build");
  }
  double video_fps = view_number(options, "record_fps");
  if (!(video_fps > 0))
    video_fps = fps;
  video_fps = std::max(video_fps, 1e-6);
  fs::path ffmpeg = native_ffmpeg();
  std::unique_ptr<VideoWriter> writer;
  render_view_frames(loadxml, tensor_array(q), options, overlays,
                     [&](size_t, std::span<const std::byte> rgb) {
                       if (!writer)
                         writer = std::make_unique<VideoWriter>(
                             ffmpeg, options.find("record_video")->text,
                             view_number(options, "record_width"),
                             view_number(options, "record_height"), video_fps);
                       writer->append(rgb);
                     });
  if (writer)
    writer->finish();
}
} // namespace umr
#endif
