#include "umr/body_asset.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
namespace umr {
namespace {
std::string read(const std::filesystem::path &p) {
  std::ifstream in(p);
  if (!in)
    throw Error("FileNotFoundError", p.string());
  return {std::istreambuf_iterator<char>(in), {}};
}
std::string text(const Value &v, const char *k,
                 const std::string &fallback = "") {
  auto *p = v.find(k);
  return p ? p->text : fallback;
}
std::filesystem::path resolve(const std::filesystem::path &base,
                              std::string s) {
  if (s.starts_with("~/")) {
    const char *home = std::getenv("HOME");
    if (home)
      s = std::string(home) + s.substr(1);
  }
  std::filesystem::path p(s);
  return std::filesystem::weakly_canonical(p.is_absolute() ? p : base / p);
}
} // namespace
BodyAsset resolve_body_asset(const std::filesystem::path &requested,
                             std::string gender) {
  std::transform(gender.begin(), gender.end(), gender.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  auto root = std::filesystem::weakly_canonical(requested), base = root;
  auto manifest_path = root / "umr_smplx_overlay.json";
  Value manifest;
  bool overlay = std::filesystem::exists(manifest_path);
  if (overlay) {
    manifest = parse_json(read(manifest_path));
    if (text(manifest, "format") != "umr_smplx_overlay_v1")
      throw Error("ValueError", "Unsupported SMPL-X overlay format");
    if (gender != text(manifest, "gender", "neutral"))
      throw Error("ValueError", "SMPL-X overlay gender mismatch");
    base = resolve(root, text(manifest, "base_model_dir"));
  }
  BodyAsset out;
  if (std::filesystem::is_regular_file(base))
    out.model = base;
  else {
    auto upper = gender;
    std::transform(upper.begin(), upper.end(), upper.begin(),
                   [](unsigned char c) { return std::toupper(c); });
    for (auto extension : {".pkl", ".npz"}) {
      auto candidate = base / ("SMPLX_" + upper + extension);
      if (std::filesystem::is_regular_file(candidate)) {
        out.model = candidate;
        break;
      }
    }
    if (out.model.empty())
      throw Error("FileNotFoundError",
                  "Could not find an SMPL-X model in " + base.string());
  }
  auto ext = out.model.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (ext != ".pkl" && ext != ".npz")
    throw Error("ValueError", "Unsupported SMPL-X model extension " + ext);
  if (overlay) {
    auto path = resolve(root, text(manifest, "template_obj"));
    std::istringstream lines(read(path));
    std::string line;
    std::vector<float> vertices;
    while (std::getline(lines, line)) {
      if (!line.starts_with("v "))
        continue;
      std::istringstream tokens(line.substr(2));
      std::string token;
      int count = 0;
      while (count < 3 && tokens >> token) {
        vertices.push_back(static_cast<float>(std::stod(token)));
        ++count;
      }
      if (count != 3)
        throw Error("ValueError", "Invalid overlay OBJ vertex");
    }
    if (vertices.empty())
      throw Error("ValueError", "SMPL-X overlay OBJ contains no vertices");
    std::vector<std::byte> bytes(vertices.size() * sizeof(float));
    std::memcpy(bytes.data(), vertices.data(), bytes.size());
    out.template_vertices =
        make_array("<f4", {vertices.size() / 3, 3}, false, std::move(bytes));
    auto key = text(manifest, "pose_scale_key", "scale");
    auto arrays = load_cache_fields(
        resolve(root, text(manifest, "parameters_npz")), {key});
    if (arrays.empty())
      throw Error("KeyError", key);
    auto &a = arrays[0].second;
    if (a.nbytes < a.itemsize)
      throw Error("IndexError", "empty pose scale");
    if (a.dtype == "<f4")
      out.pose_scale = *reinterpret_cast<const float *>(a.data);
    else if (a.dtype == "<f8")
      out.pose_scale = *reinterpret_cast<const double *>(a.data);
    else if (a.dtype == "<i8")
      out.pose_scale =
          static_cast<double>(*reinterpret_cast<const int64_t *>(a.data));
    else
      throw Error("ValueError", "unsupported overlay scale dtype");
    if (!std::isfinite(out.pose_scale) || out.pose_scale <= 0)
      throw Error("ValueError", "Invalid SMPL-X overlay pose scale");
    out.variant = text(manifest, "variant", "smplx_overlay");
  }
  return out;
}
} // namespace umr
