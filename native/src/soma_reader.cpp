#include "umr/soma_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
namespace umr {
namespace {
std::string read(const std::filesystem::path &p) {
  std::ifstream f(p);
  if (!f)
    throw Error("FileNotFoundError", p.string());
  return {std::istreambuf_iterator<char>(f), {}};
}
template <class T>
Array array(const std::vector<T> &v, const char *d, std::vector<size_t> s) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return make_array(d, s, false, std::move(b));
}
Value strings(const std::vector<std::string> &v) {
  Value a = Value::array();
  for (auto &s : v)
    a.items.push_back(Value::string(s));
  return a;
}
std::string block(const std::string &s, const std::string &key) {
  auto start = s.find(key);
  if (start == std::string::npos)
    throw Error("KeyError", "SOMA USD field not found: " + key);
  auto equal = s.find('=', start), left = s.find('[', equal);
  int depth = 0;
  if (left != std::string::npos)
    for (size_t i = left; i < s.size(); ++i) {
      if (s[i] == '[')
        ++depth;
      else if (s[i] == ']' && --depth == 0)
        return s.substr(left, i - left + 1);
    }
  throw Error("ValueError", "Unterminated SOMA USD array: " + key);
}
template <class T> std::vector<T> numbers(const std::string &s) {
  static const std::regex re(R"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)");
  std::vector<T> v;
  for (std::sregex_iterator it(s.begin(), s.end(), re), end; it != end; ++it) {
    auto text = it->str();
    if constexpr (std::is_integral_v<T>)
      v.push_back(std::stoll(text));
    else
      v.push_back(T(std::stod(text)));
  }
  return v;
}
float sum(const float *a, size_t n) {
  if (n < 8) {
    float r = -0.f;
    for (size_t i = 0; i < n; ++i)
      r += a[i];
    return r;
  }
  if (n <= 128) {
    float r[8];
    std::copy(a, a + 8, r);
    size_t i = 8;
    for (; i < n - n % 8; i += 8)
      for (int j = 0; j < 8; ++j)
        r[j] += a[i + j];
    float s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i)
      s += a[i];
    return s;
  }
  size_t h = n / 2;
  h -= h % 8;
  return sum(a, h) + sum(a + h, n - h);
}
std::vector<std::string> split(const std::string &s) {
  std::istringstream in(s);
  std::vector<std::string> out;
  std::string t;
  while (in >> t)
    out.push_back(t);
  return out;
}

Value boneseed_metadata(const std::filesystem::path &path,
                        const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  Value out = Value::object();
  std::set<std::string> parts;
  for (auto p = path;; p = p.parent_path()) {
    parts.insert(p.filename().string());
    if (p == p.parent_path() || p.empty())
      break;
  }
  std::string variant =
      parts.contains("motions_uniform") ? "uniform"
      : parts.contains("motions_proportional") || parts.contains("motions")
          ? "proportional"
          : "";
  std::smatch match;
  auto filename = path.filename().string();
  std::string actor;
  if (std::regex_search(filename, match, std::regex("A[0-9]{3}")))
    actor = match.str();
  std::vector<fs::path> roots;
  std::set<std::string> seen;
  auto add = [&](const fs::path &p) {
    auto key = fs::exists(p) ? fs::weakly_canonical(fs::absolute(p)).string()
                             : p.string();
    if (seen.insert(key).second)
      roots.push_back(p);
  };
  for (auto p = path.parent_path();; p = p.parent_path()) {
    if (fs::exists(p / "shapes") && fs::exists(p / "soma_assets"))
      add(p);
    auto name = p.filename().string();
    if (name == "motions" || name == "motions_proportional" ||
        name == "motions_uniform" || name == "bvh") {
      auto candidate = p.parent_path();
      if (fs::exists(candidate / "shapes") &&
          fs::exists(candidate / "soma_assets"))
        add(candidate);
    }
    if (p == p.parent_path() || p.empty())
      break;
  }
  std::vector<fs::path> fallback;
  if (!root.empty())
    fallback.push_back(root / "sample_data/bones-seed");
  if (auto home = std::getenv("HOME"))
    fallback.push_back(fs::path(home) / "boneseed_soma_proportional_samples");
  for (auto &p : fallback)
    if (fs::exists(p)) {
      auto relative =
          fs::weakly_canonical(fs::absolute(path))
              .lexically_relative(fs::weakly_canonical(fs::absolute(p)));
      if (!relative.empty() && *relative.begin() != "..")
        add(p);
    }
  fs::path shape;
  for (auto &r : roots) {
    auto directory =
        r / (variant == "uniform" ? "shapes/soma_uniform_fit_mhr_params"
                                  : "shapes/soma_proportion_fit_mhr_params");
    std::vector<fs::path> candidates;
    if (variant == "uniform")
      candidates.push_back(directory / "soma_base_fit_mhr_params.npz");
    if (!actor.empty())
      candidates.push_back(directory / (actor + ".npz"));
    for (auto &p : candidates)
      if (fs::exists(p)) {
        shape = p;
        break;
      }
    if (!shape.empty())
      break;
  }
  if (shape.empty())
    return out;
  std::vector<fs::path> assets;
  if (auto env = std::getenv("UMR_SOMA_ASSETS_PATH"); env && *env) {
    std::string value = env;
    if (value.starts_with("~/")) {
      if (auto home = std::getenv("HOME"))
        value = std::string(home) + value.substr(1);
    }
    assets.push_back(value);
  }
  for (auto &r : roots)
    assets.push_back(r / "soma_assets");
  for (auto &p : assets)
    if (fs::exists(p / "SOMA_neutral.npz")) {
      out.set("soma_assets_path",
              Value::string(fs::weakly_canonical(fs::absolute(p)).string()));
      break;
    }
  out.set("source_format",
          Value::string("soma_bvh_boneseed_" +
                        (variant.empty() ? "proportional" : variant)));
  out.set("soma_actor_id", Value::string(actor));
  out.set("soma_template_name",
          Value::string(variant == "uniform" ? "soma_uniform"
                        : actor.empty()      ? "soma_proportional"
                                             : "soma_" + actor));
  out.set("soma_shape_params_path", Value::string(shape.string()));
  out.set("soma_lod", Value::string("mid"));
  out.set("soma_shape_variant",
          Value::string(variant.empty() ? "proportional" : variant));
  return out;
}
} // namespace
SomaRaw read_soma_usd(const std::filesystem::path &path) {
  auto text = read(path);
  SomaRaw out;
  out.metadata = Value::object();
  out.metadata.set("path", Value::string(path.string()));
  auto names_block = block(text, "uniform token[] skel:joints");
  std::regex token("\"([^\"]+)\"");
  std::vector<std::string> names, shorts;
  for (std::sregex_iterator it(names_block.begin(), names_block.end(), token),
       end;
       it != end; ++it) {
    auto name = (*it)[1].str();
    names.push_back(name);
    auto slash = name.rfind('/');
    shorts.push_back(slash == std::string::npos ? name
                                                : name.substr(slash + 1));
  }
  out.metadata.set("joint_names", strings(names));
  out.metadata.set("joint_short_names", strings(shorts));
  auto points = numbers<float>(block(text, "point3f[] points"));
  if (points.size() % 3)
    throw Error("ValueError", "SOMA point shape is not Nx3");
  for (auto &x : points)
    x *= .01f;
  size_t n = points.size() / 3;
  auto counts = numbers<int32_t>(block(text, "int[] faceVertexCounts")),
       indices = numbers<int32_t>(block(text, "int[] faceVertexIndices"));
  std::vector<int32_t> faces;
  size_t cursor = 0;
  for (int count : counts) {
    size_t end = std::min(indices.size(), cursor + std::max(count, 0));
    for (size_t i = cursor + 1; i + 1 < end; ++i) {
      faces.push_back(indices.at(cursor));
      faces.push_back(indices[i]);
      faces.push_back(indices[i + 1]);
    }
    cursor += count;
  }
  auto joints =
      numbers<int32_t>(block(text, "int[] primvars:skel:jointIndices"));
  auto weights =
      numbers<float>(block(text, "float[] primvars:skel:jointWeights"));
  size_t influences = joints.size() / std::max<size_t>(1, n);
  if (joints.size() != n * influences || weights.size() != n * influences)
    throw Error("ValueError", "SOMA skinning influence shape mismatch");
  for (size_t i = 0; i < n; ++i) {
    float total = sum(weights.data() + i * influences, influences);
    for (size_t j = 0; j < influences; ++j)
      weights[i * influences + j] =
          total > 0 ? weights[i * influences + j] / std::max(total, 1e-8f)
                    : 0.f;
  }
  auto raw = numbers<double>(block(text, "uniform matrix4d[] bindTransforms"));
  if (raw.size() % 16)
    throw Error("ValueError", "SOMA bindTransforms shape mismatch");
  size_t transforms = raw.size() / 16;
  if (transforms != names.size())
    throw Error("ValueError",
                "SOMA bindTransforms=" + std::to_string(transforms) +
                    " but joints=" + std::to_string(names.size()) + " in " +
                    path.string());
  std::vector<double> bind(raw.size());
  for (size_t i = 0; i < transforms; ++i)
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c)
        bind[i * 16 + r * 4 + c] =
            raw[i * 16 + c * 4 + r] * (c == 3 && r < 3 ? .01 : 1.);
  out.arrays = {
      {"points", array(points, "<f4", {n, 3})},
      {"faces",
       array(faces, "<i4",
             faces.empty() ? std::vector<size_t>{0}
                           : std::vector<size_t>{faces.size() / 3, 3})},
      {"joint_indices", array(joints, "<i4", {n, influences})},
      {"joint_weights", array(weights, "<f4", {n, influences})},
      {"bind_transforms", array(bind, "<f8", {transforms, 4, 4})}};
  return out;
}
SomaRaw read_soma_bvh(const std::filesystem::path &path,
                      const std::filesystem::path &usd,
                      const std::filesystem::path &root) {
  auto text = read(path);
  std::istringstream input(text);
  std::string line;
  std::vector<std::string> names;
  std::vector<int32_t> parents, channel_offsets;
  std::vector<float> offsets, values;
  std::vector<std::vector<std::string>> channels;
  std::vector<size_t> stack;
  bool ignore = false, motion = false;
  size_t frames = 0, width = 0;
  double frame_time = 1. / 30.;
  while (std::getline(input, line)) {
    auto t = split(line);
    if (t.empty())
      continue;
    if (!motion) {
      auto tag = t[0];
      if (tag == "ROOT" || tag == "JOINT") {
        if (t.size() < 2)
          throw Error("IndexError", "BVH joint name missing");
        auto name = t[1];
        auto colon = name.rfind(':');
        if (colon != std::string::npos)
          name = name.substr(colon + 1);
        names.push_back(name);
        parents.push_back(stack.empty() ? -1 : int32_t(stack.back()));
        offsets.insert(offsets.end(), 3, 0.f);
        channels.emplace_back();
        stack.push_back(names.size() - 1);
      } else if (t.size() == 2 && t[0] == "End" && t[1] == "Site")
        ignore = true;
      else if (tag == "OFFSET" && !ignore) {
        if (stack.empty() || t.size() < 4)
          throw Error("ValueError", "Invalid BVH OFFSET");
        for (int k = 0; k < 3; ++k)
          offsets[stack.back() * 3 + k] = float(std::stod(t[k + 1])) * .01f;
      } else if (tag == "CHANNELS") {
        if (stack.empty() || t.size() < 2)
          throw Error("IndexError", "Invalid BVH CHANNELS");
        channels[stack.back()] = {t.begin() + 2, t.end()};
      } else if (tag == "}") {
        if (ignore)
          ignore = false;
        else {
          if (stack.empty())
            throw Error("IndexError", "pop from empty list");
          stack.pop_back();
        }
      } else if (tag == "MOTION") {
        motion = true;
        for (auto &ch : channels) {
          channel_offsets.push_back(width);
          width += ch.size();
        }
      }
    } else {
      if (t[0] == "Frames:")
        continue;
      if (t.size() >= 3 && t[0] == "Frame" && t[1] == "Time:") {
        frame_time = std::stod(t[2]);
        continue;
      }
      if (t.size() != width)
        throw Error("ValueError", "BVH channel count mismatch in " +
                                      path.string() +
                                      ": rows=" + std::to_string(t.size()) +
                                      " hierarchy=" + std::to_string(width));
      for (auto &s : t)
        values.push_back(float(std::stod(s)));
      ++frames;
    }
  }
  if (!motion)
    throw Error("ValueError", "BVH MOTION section not found.");
  if (!frames)
    throw Error("ValueError", "No BVH frame rows found in " + path.string());
  if (frame_time == 0)
    throw Error("ZeroDivisionError", "float division by zero");
  SomaRaw out;
  out.metadata = Value::object();
  out.metadata.set("source_format", Value::string("soma_bvh"));
  out.metadata.set("source_file", Value::string(path.string()));
  out.metadata.set("soma_usd_path", Value::string(usd.string()));
  out.metadata.set("joint_names", strings(names));
  auto cv = Value::array();
  for (auto &ch : channels)
    cv.items.push_back(strings(ch));
  out.metadata.set("channels", cv);
  out.metadata.set("num_frames", Value::integer(std::to_string(frames)));
  char fps[128];
  std::snprintf(fps, sizeof(fps), "%.6f", 1. / frame_time);
  out.metadata.set("fps", Value::floating(std::stod(fps)));
  out.metadata.set("gender", Value::string("neutral"));
  for (auto &[key, value] : boneseed_metadata(path, root).entries)
    out.metadata.set(key, value);
  out.arrays = {{"parents", array(parents, "<i4", {parents.size()})},
                {"offsets", array(offsets, "<f4", {names.size(), 3})},
                {"channel_offsets",
                 array(channel_offsets, "<i4", {channel_offsets.size()})},
                {"motion_values", array(values, "<f4", {frames, width})}};
  return out;
}
} // namespace umr
