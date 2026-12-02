#include "umr/hsi_source.hpp"
#include "umr/hsi_motion.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <fstream>
#include <set>
namespace umr {
namespace fs = std::filesystem;
namespace {
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}
Value read_json(const fs::path &p) {
  std::ifstream file(p);
  if (!file)
    throw Error("FileNotFoundError", p.string());
  return parse_json(std::string(std::istreambuf_iterator<char>(file), {}));
}
std::string get(const Value &v, const char *key, std::string fallback = {}) {
  auto p = v.find(key);
  return p && p->truth() ? p->text : fallback;
}
std::string json_ascii(const Value &v) {
  // Match json.dumps(..., sort_keys=True), including separators and Unicode
  // escaping. Objects here contain path/name strings only.
  if (v.kind == Value::Kind::Array) {
    std::string out = "[";
    for (auto &item : v.items) {
      if (out.size() > 1)
        out += ", ";
      out += json_ascii(item);
    }
    return out + "]";
  }
  if (v.kind == Value::Kind::Object) {
    auto entries = v.entries;
    std::sort(entries.begin(), entries.end(),
              [](auto &a, auto &b) { return a.first < b.first; });
    std::string out = "{";
    for (auto &[k, value] : entries) {
      if (out.size() > 1)
        out += ", ";
      out += json_ascii(Value::string(k)) + ": " + json_ascii(value);
    }
    return out + "}";
  }
  if (v.kind != Value::Kind::String)
    return v.json();
  auto quoted = v.json();
  std::string out;
  auto escaped = [&](uint32_t cp) {
    const char *hex = "0123456789abcdef";
    out += "\\u";
    for (int shift = 12; shift >= 0; shift -= 4)
      out += hex[(cp >> shift) & 15];
  };
  for (size_t i = 0; i < quoted.size();) {
    unsigned char c = quoted[i++];
    if (c < 128) {
      out += char(c);
      continue;
    }
    int n = c >= 240 ? 3 : c >= 224 ? 2 : 1;
    uint32_t cp = c & ((1 << (6 - n)) - 1);
    for (int j = 0; j < n; ++j)
      cp = (cp << 6) | (static_cast<unsigned char>(quoted.at(i++)) & 63);
    if (cp <= 0xffff)
      escaped(cp);
    else {
      cp -= 0x10000;
      escaped(0xd800 + (cp >> 10));
      escaped(0xdc00 + (cp & 1023));
    }
  }
  return out;
}
} // namespace
bool is_grail_sequence(const fs::path &path) {
  return fs::is_regular_file(path) &&
         lower(path.extension().string()) == ".pkl" &&
         path.parent_path().filename() == "recon" &&
         fs::exists(path.parent_path().parent_path() / "object_usd" /
                    (path.stem().string() + ".usd"));
}
std::string hsi_dataset_kind(const fs::path &path) {
  if (is_grail_sequence(path))
    return "grail";
  std::set<std::string> parts;
  for (auto &part : fs::weakly_canonical(path))
    parts.insert(lower(part.string()));
  if (parts.contains("omomo"))
    return "omomo";
  if (parts.contains("samp"))
    return "samp";
  Value metadata = Value::object();
  try {
    metadata = read_json(path / "metadata.json");
  } catch (const std::exception &) {
  }
  if (parts.contains("hiphi") || lower(get(metadata, "dataset")) == "hiphi")
    return "hiphi";
  return "hsi_hoi";
}
Value discover_hsi_objects(const fs::path &input) {
  auto path = fs::weakly_canonical(input);
  Value result = Value::array();
  std::set<std::string> stems;
  if (fs::is_directory(path))
    for (auto &e : fs::directory_iterator(path))
      if (e.path().extension() == ".obj" || e.path().extension() == ".xml")
        stems.insert(e.path().stem().string());
  for (auto &stem : stems) {
    auto prop = path / ("prop_" + stem + ".csv");
    if (!fs::exists(prop))
      continue;
    auto item = Value::object();
    item.set("name", Value::string(stem));
    for (auto extension : {"xml", "obj"}) {
      auto file = path / (stem + "." + extension);
      item.set(extension, Value::string(fs::exists(file) ? file.string() : ""));
    }
    item.set("prop", Value::string(prop.string()));
    result.items.push_back(item);
  }
  if (!result.items.empty() || hsi_dataset_kind(path) != "hiphi")
    return result;
  return resolve_hiphi_objects(path);
}
Value resolve_hiphi_objects(const fs::path &input) {
  auto path = fs::weakly_canonical(input);
  Value result = Value::array();
  auto metadata = read_json(path / "metadata.json");
  if (lower(get(metadata, "dataset")) != "hiphi")
    throw Error("ValueError", "metadata.json is not a HiPHI record");
  auto records = metadata.find("objects");
  if (!records || !records->truth())
    return result;
  if (records->kind != Value::Kind::Array)
    throw Error("ValueError", "HiPHI metadata field 'objects' must be a list");
  auto root = path;
  while (!fs::is_directory(root / "object_meshes")) {
    if (root == root.parent_path())
      throw Error(
          "FileNotFoundError",
          "Could not find HiPHI/object_meshes above sequence directory");
    root = root.parent_path();
  }
  for (size_t i = 0; i < records->items.size(); ++i) {
    auto &record = records->items[i];
    if (record.kind != Value::Kind::Object)
      throw Error("ValueError", "HiPHI object entry must be an object");
    auto id = get(record, "object_id",
                  get(record, "mesh_id", "object_" + std::to_string(i))),
         mesh_id = get(record, "mesh_id", id);
    fs::path mesh =
                 get(record, "mesh_path", "object_meshes/" + mesh_id + ".obj"),
             track =
                 get(record, "trajectory_path", "object_tracks/" + id + ".csv");
    if (mesh.is_relative())
      mesh = root / mesh;
    if (track.is_relative())
      track = path / track;
    mesh = fs::weakly_canonical(mesh);
    track = fs::weakly_canonical(track);
    auto xml = mesh;
    xml.replace_extension(".xml");
    auto item = Value::object();
    for (auto &[key, value] : std::vector<std::pair<std::string, std::string>>{
             {"name", id},
             {"mesh_id", mesh_id},
             {"xml", xml.string()},
             {"obj", mesh.string()},
             {"prop", track.string()}})
      item.set(key, Value::string(value));
    result.items.push_back(item);
  }
  return result;
}
Cache hsi_standard_motion(const std::string &key, const fs::path &path,
                          const fs::path &object_dir) {
  auto m = load_hsi_motion(path);
  auto objects = discover_hsi_objects(object_dir.empty() ? path : object_dir);
  auto kind = hsi_dataset_kind(path);
  auto format = kind == "hiphi"     ? "hiphi_smplx"
                : kind == "hsi_hoi" ? "hsi_hoi_smplx"
                                    : kind + "_hsi_hoi_smplx";
  Cache out{{"poses", tensor_array(m.pose)},
            {"pose_aa", tensor_array(m.pose)},
            {"trans", tensor_array(m.translation)},
            {"transl", tensor_array(m.translation)},
            {"betas", tensor_array(m.betas)},
            {"beta", tensor_array(m.betas)},
            {"gender", unicode_scalar(m.gender)},
            {"fps", tensor_array(at::tensor({float(m.fps)}))},
            {"mocap_frame_rate", tensor_array(at::tensor({float(m.fps)}))}};
  for (auto &[k, v] : std::vector<std::pair<std::string, std::string>>{
           {"source_dataset", kind},
           {"source_format", format},
           {"source_sequence_key", key},
           {"source_data_dir", path.string()},
           {"samp_output_up", m.output_up}})
    out.emplace_back(k, unicode_scalar(v));
  out.emplace_back("human_scale",
                   tensor_array(at::tensor({float(m.human_scale)})));
  out.emplace_back("human_scale_mode", unicode_scalar(m.scale_mode));
  out.emplace_back("samp_objects", unicode_scalar(json_ascii(objects)));
  return out;
}
} // namespace umr
