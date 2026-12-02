#include "umr/view_objects.hpp"
#include "umr/hsi_source.hpp"
#include "umr/smplx.hpp"
#include "umr/unicode.hpp"
#include "umr/value.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
extern "C" {
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
Cache read_view_object_motion(const std::filesystem::path &path,
                              const std::vector<int32_t> &ids,
                              const ObjectMotionOptions &options,
                              const std::array<float, 3> &offset) {
  Cache motion;
  try {
    motion = read_object_motion(path, ids, options);
  } catch (const Error &e) {
    if (e.category == "ValueError" &&
        std::string(e.what()).starts_with(
            "Object trajectory CSV missing columns"))
      return {};
    throw;
  }
  Cache result;
  for (auto &[key, a] : motion) {
    if (key == "positions") {
      auto p = array_tensor(a).clone().contiguous();
      auto data = p.data_ptr<float>();
      for (int64_t i = 0; i < p.numel(); ++i)
        data[i] += offset[i % 3];
      result.emplace_back(key, tensor_array(p));
    } else if (key != "rot_mats")
      result.emplace_back(key, a);
  }
  return result;
}

Cache convert_view_obj_mesh(const std::filesystem::path &source,
                            const std::filesystem::path &target,
                            const std::string &output_up, bool convert_y_up,
                            double scale) {
  std::ifstream in(source);
  if (!in)
    throw Error("FileNotFoundError", source.string());
  std::vector<std::string> lines;
  std::vector<size_t> vertex_ids, normal_ids;
  std::vector<float> vertices, normals;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    auto *values = line.starts_with("v ")    ? &vertices
                   : line.starts_with("vn ") ? &normals
                                             : nullptr;
    if (values) {
      std::istringstream row(line);
      std::string token;
      row >> token;
      for (int i = 0; i < 3; ++i) {
        if (!(row >> token))
          throw Error("IndexError", "list index out of range");
        size_t consumed = 0;
        double v = std::stod(token, &consumed);
        if (consumed != token.size())
          throw Error("ValueError", "invalid OBJ float");
        values->push_back(float(v));
      }
      (values == &vertices ? vertex_ids : normal_ids).push_back(lines.size());
    }
    lines.push_back(line);
  }
  if (vertices.empty())
    throw Error("ValueError", "OBJ has no vertices: " + source.string());
  auto up = output_up;
  for (char &c : up)
    c = std::tolower(static_cast<unsigned char>(c));
  float basis[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  if (convert_y_up && up == "y") {
    basis[4] = 0;
    basis[5] = -1;
    basis[7] = 1;
    basis[8] = 0;
  }
  auto transform = [&](const std::vector<float> &v) {
    std::vector<float> out(v.size());
    int64_t count = v.size() / 3;
    if (count == 1)
      cblas_sgemv64_(101, 111, 3, 3, 1, basis, 3, v.data(), 1, 0, out.data(),
                     1);
    else if (count)
      cblas_sgemm64_(101, 111, 112, count, 3, 3, 1, v.data(), 3, basis, 3, 0,
                     out.data(), 3);
    return out;
  };
  vertices = transform(vertices);
  normals = transform(normals);
  auto formatted = [](const char *prefix, const double *v) {
    std::ostringstream out;
    out << prefix << std::fixed << std::setprecision(8) << v[0] << ' ' << v[1]
        << ' ' << v[2];
    return out.str();
  };
  // NumPy 1.x promotes a float32 array when a Python scalar cannot fit float32.
  bool promote = std::isfinite(scale) &&
                 std::abs(scale) > std::numeric_limits<float>::max();
  std::vector<double> scaled(vertices.size());
  for (size_t i = 0; i < vertices.size(); ++i)
    scaled[i] = promote ? double(vertices[i]) * scale
                        : double(vertices[i] * float(scale));
  for (size_t i = 0; i < vertex_ids.size(); ++i)
    lines[vertex_ids[i]] = formatted("v ", scaled.data() + 3 * i);
  for (size_t i = 0; i < normal_ids.size(); ++i) {
    auto *n = normals.data() + 3 * i;
    float norm = std::sqrt((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2]);
    norm = std::max(norm, 1e-12f);
    double v[3];
    for (int j = 0; j < 3; ++j)
      v[j] = n[j] / norm;
    lines[normal_ids[i]] = formatted("vn ", v);
  }
  std::ofstream out(target);
  if (!out)
    throw Error("OSError", "Cannot write converted OBJ: " + target.string());
  for (auto &s : lines)
    out << s << '\n';
  out.close();
  if (!out)
    throw Error("OSError", "Cannot write converted OBJ: " + target.string());
  auto v =
      at::from_blob(scaled.data(), {int64_t(vertex_ids.size()), 3}, at::kDouble)
          .clone();
  if (!promote)
    v = v.to(at::kFloat);
  return {{"bbox_min", tensor_array(std::get<0>(v.min(0)))},
          {"bbox_max", tensor_array(std::get<0>(v.max(0)))},
          {"num_vertices", tensor_array(at::scalar_tensor(
                               int64_t(vertex_ids.size()), at::kLong))}};
}
std::vector<PreparedViewObject>
prepare_view_objects(const Cache &fields, const Value &options,
                     const std::vector<int32_t> &frames,
                     const std::filesystem::path &root,
                     const std::filesystem::path &temp_dir) {
  namespace fs = std::filesystem;
  if (!options.find("show_source_objects")->truth() &&
      !options.find("show_robot_objects")->truth())
    return {};
  std::map<std::string, Array> f(fields.begin(), fields.end());
  auto text = [&](const char *key, std::string fallback = "") {
    auto i = f.find(key);
    return i == f.end() ? fallback : unicode_scalar_text(i->second);
  };
  auto scalar = [&](const char *key, double fallback) {
    auto i = f.find(key);
    return i == f.end()
               ? fallback
               : array_tensor(i->second).reshape({-1})[0].item<double>();
  };
  auto number = [&](const char *key) {
    auto v = options.find(key);
    return v->kind == Value::Kind::Float ? v->real : std::stod(v->text);
  };
  std::vector<fs::path> candidates;
  for (const char *key :
       {"source_object_dir", "samp_sequence_dir", "source_data"})
    if (f.contains(key))
      candidates.push_back(text(key));
  auto directory = resolve_view_source_directory(candidates, root);
  if (directory.empty())
    return {};
  Value entries = Value::array();
  if (text("source_format") == "hiphi_smplx") {
    try {
      entries = resolve_hiphi_objects(directory);
    } catch (const Error &e) {
      if (e.category != "FileNotFoundError" && e.category != "ValueError")
        throw;
      std::cerr << "[RetargetVis][Objects][WARN] could not resolve HiPHI "
                   "metadata objects: "
                << e.what() << '\n';
    }
  } else {
    std::set<std::string> stems;
    for (auto &entry : fs::directory_iterator(directory))
      if (entry.path().extension() == ".obj" ||
          entry.path().extension() == ".xml")
        stems.insert(entry.path().stem().string());
    for (const auto &stem : stems) {
      auto entry = Value::object();
      entry.set("name", Value::string(stem));
      entry.set("xml", Value::string((directory / (stem + ".xml")).string()));
      entry.set("obj", Value::string((directory / (stem + ".obj")).string()));
      entry.set("prop", Value::string(
                            (directory / ("prop_" + stem + ".csv")).string()));
      entries.items.push_back(entry);
    }
  }
  if (entries.items.empty())
    return {};
  bool retarget = scalar("viewer_object_motion_in_retarget_frame", 0) != 0;
  ObjectMotionOptions motion;
  motion.output_up = retarget ? "z" : text("noitom_output_up", "y");
  motion.convert_y_up = !retarget && scalar("noitom_convert_y_up", 1);
  motion.ground_align = !retarget && scalar("noitom_ground_align", 1);
  motion.floor_y = retarget ? 0 : scalar("noitom_floor_y", 0);
  motion.ground_offset = retarget ? 0 : scalar("noitom_ground_offset", 0);
  motion.scale = retarget ? 1 : scalar("smpl_scale", 1);
  auto ids = frames;
  if (!retarget && f.contains("frame_ids")) {
    auto a =
        array_tensor(f.at("frame_ids")).to(at::kInt).contiguous().reshape({-1});
    for (auto &id : ids) {
      if (id < 0 || id >= a.numel())
        throw Error("IndexError", "source frame id out of bounds");
      id = a.data_ptr<int32_t>()[id];
    }
  }
  std::vector<PreparedViewObject> result;
  int object_id = 0;
  for (const auto &entry : entries.items) {
    int index = object_id++;
    auto stem = entry.find("name")->text;
    fs::path xml = entry.find("xml")->text, obj = entry.find("obj")->text,
             prop = entry.find("prop")->text;
    auto mode = options.find("object_render_source")->text;
    bool use_xml = fs::exists(xml) && (mode != "obj" || !fs::exists(obj));
    if (!use_xml && (mode == "xml" || !fs::exists(obj)))
      continue;
    if (!fs::exists(prop))
      continue;

    for (const char *role : {"source", "robot"}) {
      bool source = std::string(role) == "source";
      if (!options.find(source ? "show_source_objects" : "show_robot_objects")
               ->truth())
        continue;
      auto offset =
          options.find(source ? "source_object_offset" : "robot_object_offset");
      if (source && offset->kind == Value::Kind::Null)
        offset = options.find("source_slot_offset");
      std::array<float, 3> off{};
      for (size_t i = 0; i < 3; ++i) {
        auto &v = offset->items.at(i);
        off[i] = v.kind == Value::Kind::Float ? v.real : std::stod(v.text);
      }
      auto trajectory = read_view_object_motion(prop, ids, motion, off);
      if (trajectory.empty())
        continue;
      ViewObjectXml fragment;
      if (use_xml)
        fragment = view_object_xml_fragments(
            xml, index, role, number("source_object_alpha"), motion.scale);
      else {
        auto converted =
            temp_dir / ("retarget_object_" + std::to_string(index) + "_" +
                        role + "_" + obj.filename().string());
        convert_view_obj_mesh(obj, converted, motion.output_up,
                              motion.convert_y_up,
                              number("source_object_scale") * motion.scale);
        auto prefix =
            "source_object_" + std::to_string(index) + "_" + role + "_" + stem;
        fragment = view_obj_geometry_fragment(converted, prefix, result.size(),
                                              number("source_object_alpha"));
      }
      result.push_back({std::move(fragment), std::move(trajectory)});
    }
  }
  return result;
}
} // namespace umr
