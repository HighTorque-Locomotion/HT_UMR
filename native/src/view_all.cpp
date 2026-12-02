#include "umr/process.hpp"
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include "umr/video_writer.hpp"
#include "umr/view_render.hpp"
#ifdef UMR_VIEW_PASSIVE
#include "umr/view_passive.hpp"
#endif
#include "umr/view_scene.hpp"
#ifdef UMR_VIEW_VISER
#include "umr/view_viser.hpp"
#endif
#include "umr/view_workflow.hpp"
#include <ATen/TensorIndexing.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <mujoco/mujoco.h>
#include <unistd.h>
namespace umr {
namespace {
using at::indexing::Slice;
double number(const Value &v, const char *key) {
  auto p = v.find(key);
  return p->kind == Value::Kind::Float ? p->real : std::stod(p->text);
}
Array *field(Cache &v, const char *key) {
  for (auto &[k, a] : v)
    if (k == key)
      return &a;
  return nullptr;
}
struct Entry {
  std::string name;
  std::filesystem::path xml;
  Cache result;
  at::Tensor q;
  double fps;
};
struct Temp {
  std::filesystem::path path;
  ~Temp() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};
} // namespace
void run_all_view_workflow(const Value &options,
                           const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  std::vector<Entry> entries;
  for (const char *name : {"h2", "t800", "agibot_a2", "pnd_adam_lite", "g1",
                           "fourier_n1", "booster_k1", "pipluspro"}) {
    auto path = root / "output" / (std::string(name) + "_retarget") /
                ("smpl_motion_" + std::string(name) + ".npz");
    if (!fs::exists(path)) {
      std::cerr << "[RetargetVis][All][WARN] missing " << name << ": " << path
                << '\n';
      continue;
    }
    auto result = load_cache(path);
    auto a = field(result, "qpos");
    if (!a)
      throw Error("KeyError", "No qpos field found in " + path.string());
    auto q = array_tensor(*a).to(at::kDouble);
    if (q.dim() != 2)
      throw Error("ValueError", "qpos must be 2D");
    fs::path xml =
        root /
        (std::string(name) == "h2"
             ? "assets/h2_description/H2_stl_mjcf.xml"
             : "assets/PiPlusPro/xml/PiPlusPro_S_12L10A2G2H1W_ZedMini.xml");
    if (auto v = field(result, "robot_xml"))
      xml = unicode_scalar_text(*v);
    xml = resolve_view_robot_xml(xml, root);
    if (!fs::exists(xml)) {
      std::cerr << "[RetargetVis][All][WARN] missing XML for " << name << ": "
                << xml << '\n';
      continue;
    }
    double fps = 30.;
    if (auto v = field(result, "fps"))
      fps = array_tensor(*v).reshape({-1})[0].item<double>();
    entries.push_back({name, xml, std::move(result), q, fps});
  }
  if (entries.empty())
    throw Error(
        "FileNotFoundError",
        "No supported SMPL motion retarget results were found for --all mode.");
  int64_t total = entries[0].q.size(0), width = 0;
  for (auto &entry : entries) {
    total = std::min(total, entry.q.size(0));
    width += entry.q.size(1);
  }
  int64_t start = std::max<int64_t>(0, number(options, "start")),
          end = number(options, "end") < 0
                    ? total
                    : std::min<int64_t>(total, number(options, "end"));
  if (start >= end)
    throw Error("ValueError",
                "No frames selected for --all: total=" + std::to_string(total) +
                    ", start=" + std::to_string(start) +
                    ", end=" + std::to_string(end));
  std::vector<std::pair<std::string, fs::path>> robots;
  for (auto &e : entries)
    robots.emplace_back(e.name, e.xml);
  auto text = all_view_scene_xml(robots, root);
  std::string pattern = (root / ".retargetvis_all_XXXXXX.xml").string();
  int fd = mkstemps(pattern.data(), 4);
  if (fd < 0)
    throw Error("OSError", "Cannot create all-mode XML temporary file");
  close(fd);
  Temp temporary{pattern};
  {
    std::ofstream out(pattern);
    out << text;
    out.close();
    if (!out)
      throw Error("OSError", "Cannot write all-mode XML temporary file");
  }
  char error[2048]{};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(pattern.c_str(), nullptr, error, sizeof(error)),
      mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  if (width != model->nq)
    throw Error("ValueError", "Combined qpos width mismatch: results sum=" +
                                  std::to_string(width) +
                                  ", model.nq=" + std::to_string(model->nq));
  auto q = at::empty({end - start, width}, at::kDouble);
  int64_t cursor = 0;
  double center = .5 * (entries.size() - 1),
         spacing = number(options, "all_spacing");
  bool narrow_root = false;
  for (size_t i = 0; i < entries.size(); ++i) {
    auto values = entries[i].q.index({Slice(start, end)}).clone();
    narrow_root |= values.size(1) < 3;
    if (values.size(1) >= 3)
      for (int j = 0; j < 3; ++j)
        values.index({Slice(), j})
            .add_(j == 0 ? (double(i) - center) * spacing : 0.);
    q.index({Slice(), Slice(cursor, cursor + values.size(1))}).copy_(values);
    cursor += values.size(1);
  }
  Cache overlays;
  if (options.find("all_show_smpl_points")->truth()) {
    for (auto &entry : entries)
      if (field(entry.result, "source_points")) {
        auto points =
            array_tensor(*field(entry.result, "source_points")).to(at::kFloat);
        if (points.dim() != 3 || points.size(2) != 3)
          throw Error("ValueError", "source_points must have shape (T, N, 3)");
        if (end - 1 >= points.size(0))
          throw Error("ValueError",
                      "source_points has fewer frames than selected maximum");
        auto ids = at::arange(points.size(1), at::kInt);
        int64_t stride =
            std::max<int64_t>(1, number(options, "source_slot_stride"));
        ids = ids.slice(0, 0, ids.numel(), stride);
        if (number(options, "source_slot_max") > 0)
          ids = ids.slice(0, 0, int64_t(number(options, "source_slot_max")));
        ids = ids.contiguous();
        points = points.index({Slice(start, end)}).clone();
        auto colors = at::empty({ids.numel(), 4}, at::kFloat);
        for (int64_t i = 0; i < ids.numel(); ++i) {
          auto p = colors.data_ptr<float>() + 4 * i;
          p[0] = .10;
          p[1] = .55;
          p[2] = 1.;
          p[3] = number(options, "all_smpl_point_alpha");
        }
        auto offset = at::empty({3}, at::kDouble);
        for (int j = 0; j < 3; ++j) {
          auto &v = options.find("all_smpl_point_offset")->items[j];
          offset.data_ptr<double>()[j] =
              v.kind == Value::Kind::Float ? v.real : std::stod(v.text);
        }
        overlays.emplace_back("source.slot_ids", tensor_array(ids));
        overlays.emplace_back("source.colors", tensor_array(colors));
        overlays.emplace_back(
            "source.radius",
            tensor_array(at::scalar_tensor(
                number(options, "all_smpl_point_radius"), at::kDouble)));
        overlays.emplace_back("source.offset", tensor_array(offset));
        double scale = 1.;
        if (auto a = field(entry.result, "smpl_scale"))
          scale = array_tensor(*a).reshape({-1})[0].item<double>();
        if (std::abs(scale) < 1e-8)
          scale = 1.;
        if (std::isfinite(scale) &&
            std::abs(scale) > std::numeric_limits<float>::max())
          points = points.to(at::kDouble) / scale;
        else
          points = points / float(scale);
        overlays.emplace_back("source.points", tensor_array(points));
        break;
      }
  }
  if (const char *audit = std::getenv("UMR_VIEW_WORKFLOW_AUDIT")) {
    auto copy = overlays;
    copy.emplace_back("playback.qpos", tensor_array(q));
    save_result_npz(audit, copy, false);
  }
  double fps = number(options, "fps");
  if (!(fps > 0))
    fps = entries[0].fps;
  std::cout << "[RetargetVis][All] robots=" << entries.size()
            << ", frames=" << (end - start) << "/" << total << ", fps=" << fps
            << '\n';
  if (options.find("dry_run")->truth())
    return;
  if (narrow_root)
    throw Error("ValueError",
                "all-mode root position requires three qpos columns");
  if (options.find("record_video")->kind == Value::Kind::Null) {
#ifdef UMR_VIEW_VISER
    if (options.find("viewer_backend")->text == "viser") {
      run_viser_viewer(pattern, tensor_array(q), options, overlays, fps, root,
                       true,
                       std::max(number(options, "camera_distance"),
                                spacing * std::max(2.5, .7 * entries.size())));
      return;
    }
#endif
#ifdef UMR_VIEW_PASSIVE
    // Original --all uses passive for both passive and glfw-ui selections.
    if (options.find("viewer_backend")->text != "viser") {
      run_passive_viewer(
          pattern, tensor_array(q), options, overlays, fps, true,
          std::max(number(options, "camera_distance"),
                   spacing * std::max(2.5, .7 * entries.size())));
      return;
    }
#endif
    throw Error("RuntimeError",
                "Requested all-mode viewer backend is not enabled in this native build");
  }
  double video_fps = number(options, "record_fps");
  if (!(video_fps > 0))
    video_fps = fps;
  video_fps = std::max(video_fps, 1e-6);
  std::unique_ptr<VideoWriter> writer;
  render_view_frames(pattern, tensor_array(q), options, overlays,
                     [&](size_t, std::span<const std::byte> bytes) {
                       if (!writer)
                         writer = std::make_unique<VideoWriter>(
                             native_ffmpeg(),
                             options.find("record_video")->text,
                             number(options, "record_width"),
                             number(options, "record_height"), video_fps);
                       writer->append(bytes);
                     });
  if (writer)
    writer->finish();
}
} // namespace umr
