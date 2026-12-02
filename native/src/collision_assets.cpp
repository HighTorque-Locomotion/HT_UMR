#include "umr/collision_assets.hpp"
#include "umr/convex_components.hpp"
#include "umr/mesh_process.hpp"
#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <set>
#include <sstream>
#include <sys/file.h>
#include <unistd.h>
extern "C" void dgesdd_64_(const char *, const int64_t *, const int64_t *,
                           double *, const int64_t *, double *, double *,
                           const int64_t *, double *, const int64_t *, double *,
                           const int64_t *, int64_t *, int64_t *);
namespace umr {
namespace fs = std::filesystem;
namespace {
bool equal(const Value &a, const Value &b) {
  if (a.kind == Value::Kind::Object && b.kind == Value::Kind::Object) {
    if (a.entries.size() != b.entries.size())
      return false;
    for (auto &[k, v] : a.entries) {
      auto p = b.find(k);
      if (!p || !equal(v, *p))
        return false;
    }
    return true;
  }
  if (a.kind == Value::Kind::Array && b.kind == Value::Kind::Array) {
    if (a.items.size() != b.items.size())
      return false;
    for (size_t i = 0; i < a.items.size(); ++i)
      if (!equal(a.items[i], b.items[i]))
        return false;
    return true;
  }
  if ((a.kind == Value::Kind::Integer || a.kind == Value::Kind::Float) &&
      (b.kind == Value::Kind::Integer || b.kind == Value::Kind::Float))
    return (a.kind == Value::Kind::Float ? a.real : std::stod(a.text)) ==
           (b.kind == Value::Kind::Float ? b.real : std::stod(b.text));
  return a.json() == b.json();
}
std::string text(const Value &v, const char *k) {
  auto p = v.find(k);
  return p ? p->text : "";
}
std::string hash(const fs::path &p) {
  std::ifstream file(p, std::ios::binary);
  if (!file)
    throw Error("FileNotFoundError", p.string());
  SHA256_CTX ctx;
  SHA256_Init(&ctx);
  char buffer[1 << 16];
  while (file) {
    file.read(buffer, sizeof buffer);
    SHA256_Update(&ctx, buffer, file.gcount());
  }
  unsigned char bytes[SHA256_DIGEST_LENGTH];
  SHA256_Final(bytes, &ctx);
  std::string out;
  for (auto b : bytes) {
    out += "0123456789abcdef"[b >> 4];
    out += "0123456789abcdef"[b & 15];
  }
  return out;
}
Value coacd_metadata(const CoacdOptions &o) {
  auto v = Value::object();
  for (auto &[k, x] : std::vector<std::pair<std::string, int>>{
           {"preprocess_resolution", o.preprocess_resolution},
           {"max_convex_hull", o.max_convex_hull},
           {"mcts_iterations", o.mcts_iterations},
           {"mcts_max_depth", o.mcts_max_depth},
           {"mcts_nodes", o.mcts_nodes},
           {"resolution", o.resolution},
           {"seed", int(o.seed)}})
    v.set(k, Value::integer(std::to_string(x)));
  v.set("threshold", Value::floating(o.threshold));
  v.set("pca", Value::logical(o.pca));
  return v;
}
std::vector<fs::path> parts(const fs::path &dir) {
  std::vector<fs::path> out;
  if (fs::is_directory(dir))
    for (auto &e : fs::directory_iterator(dir))
      if (e.path().filename().string().starts_with("collision_") &&
          e.path().extension() == ".obj")
        out.push_back(e.path());
  auto index = [](auto &p) {
    auto s = p.stem().string();
    s = s.substr(s.find_last_of('_') + 1);
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) {
          return std::isdigit(c);
        }))
      return INT64_MAX;
    return int64_t(std::stoll(s));
  };
  std::stable_sort(out.begin(), out.end(),
                   [&](auto &a, auto &b) { return index(a) < index(b); });
  return out;
}
bool valid(const fs::path &p) {
  try {
    auto a = read_collision_obj(p, false);
    std::set<std::array<double, 3>> unique;
    for (auto v : a.mesh.vertices) {
      for (auto &x : v)
        x = std::nearbyint(x * 1e10) / 1e10;
      unique.insert(v);
    }
    if (unique.size() < 4)
      return false;
    std::array<double, 3> mean{};
    for (auto &v : unique)
      for (int k = 0; k < 3; ++k)
        mean[k] += v[k];
    for (auto &x : mean)
      x /= unique.size();
    int64_t m = unique.size(), n = 3, lda = m, one = 1, info = 0, lwork = -1;
    std::vector<double> matrix(m * 3);
    size_t i = 0;
    for (auto &v : unique) {
      for (int k = 0; k < 3; ++k)
        matrix[i + k * m] = v[k] - mean[k];
      ++i;
    }
    double singular[3], dummy = 0, query = 0;
    int64_t iwork[24];
    char job = 'N';
    dgesdd_64_(&job, &m, &n, matrix.data(), &lda, singular, &dummy, &one,
               &dummy, &one, &query, &lwork, iwork, &info);
    if (info)
      return false;
    lwork = int64_t(query);
    std::vector<double> work(lwork);
    dgesdd_64_(&job, &m, &n, matrix.data(), &lda, singular, &dummy, &one,
               &dummy, &one, work.data(), &lwork, iwork, &info);
    if (info)
      return false;
    auto threshold = singular[0] * double(std::max(m, n)) *
                     std::numeric_limits<double>::epsilon();
    return singular[2] > threshold;
  } catch (const std::exception &) {
    return false;
  }
}
std::vector<fs::path> sanitize(const fs::path &dir) {
  std::vector<fs::path> kept;
  for (auto &p : parts(dir)) {
    if (valid(p))
      kept.push_back(p);
    else
      fs::remove(p);
  }
  std::vector<fs::path> out;
  for (size_t i = 0; i < kept.size(); ++i) {
    auto temp = dir / (".collision_" + std::to_string(i) + ".obj.tmp");
    fs::rename(kept[i], temp);
    out.push_back(temp);
  }
  for (size_t i = 0; i < out.size(); ++i) {
    auto p = dir / ("collision_" + std::to_string(i) + ".obj");
    fs::rename(out[i], p);
    out[i] = p;
  }
  return out;
}
void write_obj(const fs::path &file, const ConvexMesh &m) {
  std::ofstream out(file);
  if (!out)
    throw Error("OSError", "Cannot save collision mesh");
  out << "# https://github.com/mikedh/trimesh\n"
      << std::fixed << std::setprecision(8);
  for (auto &v : m.vertices)
    out << "v " << v[0] << " " << v[1] << " " << v[2] << "\n";
  for (auto &f : m.faces)
    out << "f " << f[0] + 1 << " " << f[1] + 1 << " " << f[2] + 1 << "\n";
  out << "\n";
  if (!out)
    throw Error("OSError", "Cannot save collision mesh");
}
std::string escape(std::string s) {
  std::string out;
  for (auto c : s) {
    if (c == '&')
      out += "&amp;";
    else if (c == '<')
      out += "&lt;";
    else if (c == '\"')
      out += "&quot;";
    else
      out += c;
  }
  return out;
}
void write_xml(const fs::path &xml, const fs::path &obj,
               const std::vector<fs::path> &parts, double scale) {
  auto stem = obj.stem().string();
  static const std::pair<uint32_t, uint32_t> ranges[] = {
#include "umr/unicode_alnum.inc"
  };
  static const std::pair<uint32_t, const char *> lowercase[] = {
#include "umr/unicode_lower.inc"
  };
  std::string name;
  for (size_t i = 0; i < stem.size();) {
    auto start = i;
    unsigned char first = stem[i++];
    uint32_t cp = first;
    int extra = first >= 240 ? 3 : first >= 224 ? 2 : first >= 192 ? 1 : 0;
    if (extra)
      cp = first & ((1 << (6 - extra)) - 1);
    for (int j = 0; j < extra; ++j)
      cp = (cp << 6) | (static_cast<unsigned char>(stem.at(i++)) & 63);
    auto range =
        std::lower_bound(std::begin(ranges), std::end(ranges), cp,
                         [](auto &r, uint32_t c) { return r.second < c; });
    if (range == std::end(ranges) || range->first > cp) {
      name += '_';
      continue;
    }
    auto mapped =
        std::lower_bound(std::begin(lowercase), std::end(lowercase), cp,
                         [](auto &r, uint32_t c) { return r.first < c; });
    name += mapped != std::end(lowercase) && mapped->first == cp
                ? std::string(mapped->second)
                : stem.substr(start, i - start);
  }
  auto begin = name.find_first_not_of('_');
  name = begin == std::string::npos
             ? "hiphi_object"
             : name.substr(begin, name.find_last_not_of('_') - begin + 1);
  name = escape(name);
  std::ostringstream size;
  size << std::setprecision(12) << scale << " " << scale << " " << scale;
  std::ofstream out(xml);
  out << "<?xml version='1.0' encoding='utf-8'?>\n<mujoco model=\"" << name
      << "\"><compiler angle=\"radian\" autolimits=\"true\"/><option "
         "timestep=\"0.002\" gravity=\"0 0 -9.81\"/><asset><material "
         "name=\"obj_visual\" rgba=\"0.75 0.72 0.66 1\"/><mesh name=\""
      << name << "_visual_mesh\" file=\"" << escape(obj.filename().string())
      << "\" scale=\"" << size.str() << "\"/>";
  for (size_t i = 0; i < parts.size(); ++i)
    out << "<mesh name=\"" << name << "_collision_" << i << "_mesh\" file=\""
        << escape(fs::relative(parts[i], xml.parent_path()).generic_string())
        << "\" scale=\"" << size.str() << "\"/>";
  out << "</asset><worldbody><body name=\"" << name
      << "\" pos=\"0 0 0\"><freejoint name=\"" << name
      << "_freejoint\"/><geom name=\"" << name
      << "_visual\" type=\"mesh\" mesh=\"" << name
      << "_visual_mesh\" material=\"obj_visual\" group=\"2\" contype=\"0\" "
         "conaffinity=\"0\" quat=\"0.707106781 0.707106781 0 0\"/>";
  for (size_t i = 0; i < parts.size(); ++i)
    out << "<geom name=\"" << name << "_collision_" << i
        << "\" type=\"mesh\" mesh=\"" << name << "_collision_" << i
        << "_mesh\" group=\"3\" contype=\"1\" conaffinity=\"1\" friction=\"1 "
           "0.005 0.0001\" rgba=\"0.25 0.45 0.8 0.15\" quat=\"0.707106781 "
           "0.707106781 0 0\"/>";
  out << "</body></worldbody></mujoco>\n";
  if (!out)
    throw Error("OSError", "Cannot write object MJCF");
}
void validate_xml(const fs::path &xml, size_t count) {
  char error[2048];
  auto m = mj_loadXML(xml.c_str(), nullptr, error, sizeof error);
  if (!m)
    throw Error("ValueError", error);
  size_t actual = 0;
  for (int i = 0; i < m->ngeom; ++i)
    actual += m->geom_group[i] == 3;
  mj_deleteModel(m);
  if (actual != count)
    throw Error("ValueError", "MJCF collision geom mismatch");
}
} // namespace
std::pair<std::vector<fs::path>, std::string>
build_collision_assets(const fs::path &obj, const fs::path &dir,
                       const CoacdOptions &options) {
  fs::create_directories(dir.parent_path());
  auto lock_path =
      dir.parent_path() / ("." + dir.filename().string() + ".lock");
  int fd = open(lock_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
  if (fd < 0)
    throw Error("OSError", "Cannot open collision cache lock");
  struct Guard {
    int fd;
    ~Guard() { close(fd); }
  } guard{fd};
  if (flock(fd, LOCK_EX))
    throw Error("OSError", "Cannot lock collision cache");
  auto method_file = dir / "method.txt";
  if (!parts(dir).empty() && fs::exists(method_file)) {
    auto cached = sanitize(dir);
    if (!cached.empty()) {
      std::ifstream in(method_file);
      std::string method;
      std::getline(in, method);
      return {cached, method};
    }
  }
  fs::create_directories(dir);
  for (auto &e : fs::directory_iterator(dir))
    if (e.path().extension() == ".obj")
      fs::remove(e.path());
  auto mesh = read_collision_obj(obj);
  auto exact = exact_convex_components(mesh.mesh);
  std::vector<ConvexMesh> generated;
  std::string method;
  if (exact) {
    generated = *exact;
    method = "exact_convex_components";
  } else {
    generated = decompose_coacd(mesh.mesh, options);
    method = "obj2mjcf_coacd";
    for (auto &p : generated) {
      AttributedMesh a;
      a.mesh = std::move(p);
      process_collision_mesh(a);
      p = std::move(a.mesh);
    }
  }
  for (size_t i = 0; i < generated.size(); ++i)
    write_obj(dir / ("collision_" + std::to_string(i) + ".obj"), generated[i]);
  auto result = sanitize(dir);
  if (result.empty())
    throw Error("RuntimeError",
                "Convex decomposition produced no collision parts");
  std::ofstream(method_file) << method << "\n";
  return {result, method};
}
void prepare_hiphi_object(const Value &item, double scale, bool overwrite,
                          bool validate, const CoacdOptions *custom_options) {
  if (scale <= 0)
    throw Error("ValueError", "--mesh-scale must be positive");
  fs::path obj = text(item, "obj"), xml = text(item, "xml");
  if (!fs::is_regular_file(obj))
    throw Error("FileNotFoundError", obj.string());
  if (xml.parent_path().filename() != "object_meshes")
    throw Error("ValueError",
                "Resolved object is not inside shared object_meshes");
  auto dir = xml.parent_path() / "object_collision" / obj.stem(),
       meta = dir / "metadata.json";
  CoacdOptions options;
  options.threshold = .03;
  options.max_convex_hull = 32;
  options.mcts_iterations = 200;
  if (custom_options)
    options = *custom_options;
  auto expected = Value::object();
  expected.set("asset_version", Value::integer("2"));
  expected.set("source_obj", Value::string(obj.filename().string()));
  expected.set("source_sha256", Value::string(hash(obj)));
  expected.set("mesh_scale", Value::floating(scale));
  expected.set("coacd_args", coacd_metadata(options));
  if (fs::is_regular_file(meta) && fs::is_regular_file(xml) && !overwrite) {
    std::ifstream in(meta);
    auto saved =
        parse_json(std::string(std::istreambuf_iterator<char>(in), {}));
    bool same = true;
    for (auto &[key, value] : expected.entries) {
      auto old = saved.find(key);
      if (!old || !equal(*old, value))
        same = false;
    }
    auto cached = parts(dir);
    if (same && !cached.empty()) {
      if (validate)
        validate_xml(xml, cached.size());
      return;
    }
  }
  if (fs::exists(dir))
    fs::remove_all(dir);
  fs::create_directories(dir);
  auto [generated, method] = build_collision_assets(obj, dir, options);
  write_xml(xml, obj, generated, scale);
  if (validate)
    validate_xml(xml, generated.size());
  expected.set("object_id", Value::string(text(item, "name")));
  expected.set("mesh_id", Value::string(text(item, "mesh_id")));
  expected.set("xml", Value::string(xml.filename().string()));
  expected.set("decomposition_method", Value::string(method));
  expected.set("collision_parts",
               Value::integer(std::to_string(generated.size())));
  std::ofstream(meta) << expected.json() << "\n";
}
} // namespace umr
