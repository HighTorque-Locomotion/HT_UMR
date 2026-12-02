#include "umr/grail_assets.hpp"
#include "umr/collision_assets.hpp"
#include "umr/grail_motion.hpp"
#include "umr/grail_usd.hpp"
#include "umr/hsi_config.hpp"
#include "umr/hsi_source.hpp"
#include "umr/mesh_process.hpp"
#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <sys/file.h>
#include <unistd.h>
namespace umr {
namespace fs = std::filesystem;
namespace {
Value get(const Value &v, const char *key, Value fallback = {}) {
  auto p = v.find(key);
  return p ? *p : fallback;
}
std::string text(const Value &v, const char *key) {
  auto p = v.find(key);
  return p ? p->text : "";
}
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? v.boolean
                                       : std::stod(v.text);
}
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}
Value read_json(const fs::path &path) {
  std::ifstream in(path);
  if (!in)
    throw Error("FileNotFoundError", path.string());
  return parse_json(std::string(std::istreambuf_iterator<char>(in), {}));
}
void write_json(const fs::path &path, const Value &v) {
  std::ofstream out(path);
  out << v.json() << "\n";
  if (!out)
    throw Error("OSError", "Cannot save GRAIL metadata");
}
fs::path texture_for(const fs::path &root, const std::string &stem) {
  auto dir = root / "object_usd/textures" / stem;
  std::vector<fs::path> files;
  if (fs::is_directory(dir))
    for (auto &e : fs::directory_iterator(dir))
      files.push_back(e.path());
  std::sort(files.begin(), files.end());
  for (auto &file : files) {
    auto ext = lower(file.extension().string());
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".webp")
      return file;
  }
  return {};
}
bool current(const fs::path &dir) {
  for (auto name : {"grail_object.xml", "grail_object.obj",
                    "prop_grail_object.csv", "metadata.json"})
    if (!fs::exists(dir / name))
      return false;
  try {
    auto metadata = read_json(dir / "metadata.json");
    auto count =
        int64_t(number(get(metadata, "collision_parts", Value::integer("0"))));
    if (number(get(metadata, "asset_version", Value::integer("0"))) != 3 ||
        count <= 0)
      return false;
    for (int64_t i = 0; i < count; ++i)
      if (!fs::exists(dir /
                      ("grail_object_collision_" + std::to_string(i) + ".obj")))
        return false;
    return true;
  } catch (const std::exception &) {
    return false;
  }
}
std::string geometry_hash(const ConvexMesh &m) {
  std::vector<std::array<double, 3>> vertices = m.vertices;
  for (auto &v : vertices)
    for (auto &x : v)
      x = std::nearbyint(x * 1e8) / 1e8;
  std::vector<std::array<int64_t, 3>> faces;
  for (auto f : m.faces)
    faces.push_back({f[0], f[1], f[2]});
  SHA256_CTX state;
  SHA256_Init(&state);
  SHA256_Update(&state, vertices.data(), vertices.size() * 24);
  SHA256_Update(&state, faces.data(), faces.size() * 24);
  unsigned char bytes[SHA256_DIGEST_LENGTH];
  SHA256_Final(bytes, &state);
  std::string out;
  for (int i = 0; i < 10; ++i) {
    out += "0123456789abcdef"[bytes[i] >> 4];
    out += "0123456789abcdef"[bytes[i] & 15];
  }
  return out;
}
Value options_metadata(const CoacdOptions &o) {
  auto v = Value::object();
  for (auto &[k, n] : std::vector<std::pair<std::string, int>>{
           {"preprocess_resolution", o.preprocess_resolution},
           {"max_convex_hull", o.max_convex_hull},
           {"mcts_iterations", o.mcts_iterations},
           {"mcts_max_depth", o.mcts_max_depth},
           {"mcts_nodes", o.mcts_nodes},
           {"resolution", o.resolution},
           {"seed", int(o.seed)}})
    v.set(k, Value::integer(std::to_string(n)));
  v.set("threshold", Value::floating(o.threshold));
  v.set("pca", Value::logical(o.pca));
  return v;
}
void write_xml(const fs::path &file, size_t parts) {
  std::ofstream out(file);
  out << "<mujoco model=\"grail_object\"><asset><mesh "
         "name=\"grail_object_visual_mesh\" file=\"grail_object.obj\"/>";
  for (size_t i = 0; i < parts; ++i)
    out << "<mesh name=\"grail_object_collision_" << i
        << "_mesh\" file=\"grail_object_collision_" << i << ".obj\"/>";
  out << "</asset><worldbody><body name=\"grail_object\"><freejoint "
         "name=\"grail_object_freejoint\"/><geom name=\"grail_object_visual\" "
         "type=\"mesh\" mesh=\"grail_object_visual_mesh\" group=\"2\" "
         "contype=\"0\" conaffinity=\"0\" rgba=\"1 1 1 1\"/>";
  for (size_t i = 0; i < parts; ++i)
    out << "<geom name=\"grail_object_collision_" << i
        << "\" type=\"mesh\" mesh=\"grail_object_collision_" << i
        << "_mesh\" group=\"3\" contype=\"1\" conaffinity=\"1\" rgba=\"0.25 "
           "0.45 0.8 0.15\"/>";
  out << "</body></worldbody></mujoco>\n";
  if (!out)
    throw Error("OSError", "Cannot save GRAIL MJCF");
}
void validate_xml(const fs::path &path, size_t count) {
  char error[2048];
  auto m = mj_loadXML(path.c_str(), nullptr, error, sizeof error);
  if (!m)
    throw Error("ValueError", error);
  size_t actual = 0;
  for (int i = 0; i < m->ngeom; ++i)
    actual += m->geom_group[i] == 3;
  mj_deleteModel(m);
  if (actual != count)
    throw Error("ValueError", "MJCF collision geom mismatch");
}
struct Lock {
  int fd;
  explicit Lock(const fs::path &p) {
    fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd < 0)
      throw Error("OSError", "Cannot create GRAIL sequence lock");
    if (flock(fd, LOCK_EX)) {
      close(fd);
      throw Error("OSError", "Cannot lock GRAIL sequence");
    }
  }
  ~Lock() { close(fd); }
};
} // namespace
Value convert_grail_sequence(const fs::path &recon, const fs::path &root,
                             const fs::path &output,
                             const CoacdOptions &options, bool overwrite,
                             bool validate) {
  fs::create_directories(output);
  auto stem = recon.stem().string();
  Lock lock(output / ("." + hsi_safe_name(stem) + ".sequence.lock"));
  auto dir = output / hsi_safe_name(stem),
       metadata_path = dir / "metadata.json";
  if (fs::exists(metadata_path) && !overwrite) {
    // The standalone reference reads metadata before checking asset files.
    // Malformed metadata must fail, not silently trigger regeneration.
    auto meta = read_json(metadata_path);
    (void)number(get(meta, "collision_parts", Value::integer("0")));
    (void)number(get(meta, "asset_version", Value::integer("0")));
    if (current(dir)) {
      meta.set("status", Value::string("reused"));
      return meta;
    }
  }
  fs::create_directories(dir);
  auto payload = read_pickle(recon), object = payload->find("obj_data");
  auto usd = root / "object_usd" / (stem + ".usd"),
       obj = dir / "grail_object.obj", texture = texture_for(root, stem);
  export_grail_usd_obj(usd, obj, texture, grail_object_scale(object));
  Value texture_name;
  if (!texture.empty()) {
    auto local = dir / ("texture" + lower(texture.extension().string()));
    fs::copy_file(texture, local, fs::copy_options::overwrite_existing);
    fs::last_write_time(local, fs::last_write_time(texture));
    auto mtl = obj;
    mtl.replace_extension(".mtl");
    std::ifstream in(mtl);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line))
      lines.push_back(line.starts_with("map_Kd ")
                          ? "map_Kd " + local.filename().string()
                          : line);
    in.close();
    std::ofstream out(mtl);
    for (auto &l : lines)
      out << l << "\n";
    texture_name = Value::string(local.filename().string());
  }
  auto mesh = read_collision_obj(obj);
  auto digest = geometry_hash(mesh.mesh);
  auto [cached, method] = build_collision_assets(
      obj, output / "_collision_cache" / digest, options);
  for (auto &e : fs::directory_iterator(dir))
    if (e.path().filename().string().starts_with("grail_object_collision_") &&
        e.path().extension() == ".obj")
      fs::remove(e.path());
  for (size_t i = 0; i < cached.size(); ++i) {
    auto target =
        dir / ("grail_object_collision_" + std::to_string(i) + ".obj");
    std::error_code error;
    fs::create_hard_link(cached[i], target, error);
    if (error) {
      fs::copy_file(cached[i], target, fs::copy_options::overwrite_existing);
      fs::last_write_time(target, fs::last_write_time(cached[i]));
    }
  }
  auto xml = dir / "grail_object.xml";
  write_xml(xml, cached.size());
  auto frames =
      write_grail_object_motion(dir / "prop_grail_object.csv", object);
  if (validate)
    validate_xml(xml, cached.size());
  auto meta = Value::object();
  meta.set("asset_version", Value::integer("3"));
  meta.set("sequence_key", Value::string(stem));
  meta.set("source_usd", Value::string(usd.string()));
  meta.set("geometry_digest", Value::string(digest));
  meta.set("decomposition_method", Value::string(method));
  meta.set("collision_parts", Value::integer(std::to_string(cached.size())));
  meta.set("frames", Value::integer(std::to_string(frames)));
  meta.set("texture", texture_name);
  meta.set("coacd_args", options_metadata(options));
  meta.set("status", Value::string("converted"));
  write_json(metadata_path, meta);
  return meta;
}
fs::path prepare_grail_assets(const std::string &key, const fs::path &sequence,
                              const Value &config, bool force, bool dry,
                              const fs::path &work, const fs::path &repo) {
  if (!is_grail_sequence(sequence))
    throw Error("ValueError", "Not a GRAIL sequence");
  auto root = sequence.parent_path().parent_path();
  auto object = config_section(config_section(config, "hsi_hoi"), "object");
  auto offline = get(object, "grail_mjcf_dir");
  if (offline.kind == Value::Kind::String) {
    auto s = lower(offline.text);
    auto first = s.find_first_not_of(" \t\r\n"),
         last = s.find_last_not_of(" \t\r\n");
    if (first != std::string::npos &&
        s.substr(first, last - first + 1) == "auto")
      offline = Value::string((root / "object_mjcf").string());
  }
  if (offline.truth()) {
    auto output = resolve_path(offline.text, config, repo),
         dir = output / hsi_safe_name(key);
    if (current(dir) || dry)
      return dir;
    if (!get(object, "grail_auto_prepare_mjcf", Value::logical(true)).truth())
      throw Error("FileNotFoundError",
                  "Offline GRAIL convex MJCF not found: " + dir.string());
    auto recon = root / "recon" / (key + ".pkl");
    if (!fs::is_regular_file(recon))
      throw Error("FileNotFoundError",
                  "GRAIL recon sequence not found: " + key);
    CoacdOptions options;
    options.threshold =
        number(get(object, "grail_coacd_threshold", Value::floating(.03)));
    options.max_convex_hull = int(number(
        get(object, "grail_coacd_max_convex_hull", Value::integer("32"))));
    options.mcts_iterations = int(number(
        get(object, "grail_coacd_mcts_iterations", Value::integer("200"))));
    options.resolution = int(
        number(get(object, "grail_coacd_resolution", Value::integer("2000"))));
    convert_grail_sequence(recon, root, output, options);
    auto manifest_path = output / "manifest.json";
    Value previous = Value::object();
    try {
      if (fs::exists(manifest_path))
        previous = read_json(manifest_path);
    } catch (const std::exception &) {
    }
    auto sequences = get(previous, "sequences", Value::object());
    sequences.set(key, Value::string(hsi_safe_name(key)));
    auto by_key = Value::object(), failures = Value::array();
    for (auto &v : get(previous, "failures", Value::array()).items)
      if (v.kind == Value::Kind::Object && get(v, "sequence_key").truth())
        by_key.set(text(v, "sequence_key"), v);
    for (auto &[failure_key, value] : by_key.entries)
      if (failure_key != key)
        failures.items.push_back(value);

    auto manifest = Value::object();
    manifest.set("asset_version", Value::integer("3"));
    manifest.set("sequences", sequences);
    manifest.set("failures", failures);
    write_json(manifest_path, manifest);
    if (!failures.items.empty())
      throw Error("RuntimeError",
                  "GRAIL conversion manifest retains failed sequences");
    if (current(dir))
      return dir;
    throw Error("RuntimeError",
                "GRAIL preparation completed without valid assets");
  }
  auto dir = work / "grail_objects" / hsi_safe_name(key),
       version = dir / ".grail_asset_version";
  bool valid = false;
  if (fs::exists(version)) {
    std::ifstream in(version);
    std::string v;
    in >> v;
    valid = v == "3";
  }
  if (!force && valid && fs::exists(dir / "grail_object.obj") &&
      fs::exists(dir / "grail_object.xml") &&
      fs::exists(dir / "prop_grail_object.csv"))
    return dir;
  if (dry)
    return dir;
  fs::create_directories(dir);
  auto payload = read_pickle(sequence), data = payload->find("obj_data");
  export_grail_usd_obj(
      root / "object_usd" / (sequence.stem().string() + ".usd"),
      dir / "grail_object.obj", texture_for(root, sequence.stem().string()),
      grail_object_scale(data));
  std::ofstream(dir / "grail_object.xml")
      << "<mujoco model=\"grail_object\">\n  <asset><mesh "
         "name=\"grail_object_mesh\" file=\"grail_object.obj\"/></asset>\n  "
         "<worldbody><body name=\"grail_object\"><freejoint "
         "name=\"grail_object_freejoint\"/><geom name=\"grail_object_visual\" "
         "type=\"mesh\" mesh=\"grail_object_mesh\" rgba=\"1 1 1 "
         "1\"/></body></worldbody>\n</mujoco>\n";
  write_grail_object_motion(dir / "prop_grail_object.csv", data);
  std::ofstream(version) << "3\n";
  return dir;
}
} // namespace umr
