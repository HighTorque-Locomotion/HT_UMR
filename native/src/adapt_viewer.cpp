#include "umr/adapt_viewer.hpp"
#include "umr/mesh_binding.hpp"
#include "umr/smplx.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
namespace umr {
namespace {
namespace fs = std::filesystem;
const Array &field(const Cache &c, const char *key) {
  for (auto &[k, v] : c)
    if (k == key)
      return v;
  throw Error("KeyError", key);
}
template <class T> std::vector<T> values(const Array &a, at::ScalarType dtype) {
  auto t = array_tensor(a).to(dtype).contiguous();
  std::vector<T> out(t.nbytes() / sizeof(T));
  std::memcpy(out.data(), t.data_ptr(), t.nbytes());
  return out;
}
template <class T> Array array(const std::vector<T> &v, const char *dtype) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return make_array(dtype, {v.size()}, false, std::move(b));
}
template <class T> void binary(const fs::path &p, const std::vector<T> &v) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
  if (!f)
    throw Error("OSError", "Could not write " + p.string());
}
float pairwise(const float *a, size_t n) {
  if (n < 8) {
    float sum = -0.f;
    for (size_t i = 0; i < n; ++i)
      sum += a[i];
    return sum;
  }
  if (n <= 128) {
    float r[8];
    std::copy(a, a + 8, r);
    size_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j)
        r[j] += a[i + j];
    float sum =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i)
      sum += a[i];
    return sum;
  }
  size_t h = (n / 2) / 8 * 8;
  return pairwise(a, h) + pairwise(a + h, n - h);
}
std::vector<Float3> grounded(std::vector<Float3> p, double offset) {
  if (p.empty())
    throw Error("ValueError", "zero-size array to reduction operation minimum");
  float minimum = p[0][1];
  for (auto &v : p)
    minimum = std::min(minimum, v[1]);
  for (auto &v : p) {
    v[1] -= minimum;
    v[0] += float(offset);
  }
  return p;
}
} // namespace
fs::path export_adapt_viewer(const Value &config, const fs::path &root,
                             const fs::path &dataset_path,
                             const fs::path &slots_path) {
  auto adapt = config_section(config, "adapt");
  auto p = adapt.find("correspondence_viewer_out");
  auto output = p && p->kind != Value::Kind::Null
                    ? resolve_path(p->text, config, root)
                    : root / "output/adapt_correspondence_viewer";
  auto dataset = load_cache(dataset_path), slots = load_cache(slots_path);
  auto targets = values<Float3>(field(slots, "target_points"), at::kFloat),
       learned =
           values<Float3>(field(slots, "reconstructed_slots"), at::kFloat);
  size_t n = array_tensor(field(slots, "reconstructed_slots")).size(1);
  size_t input_n = array_tensor(field(slots, "target_points")).size(1);
  std::array<MeshBinding, 2> bindings;
  for (int i = 0; i < 2; ++i) {
    auto vk = "mesh_vertices_" + std::to_string(i),
         fk = "mesh_faces_" + std::to_string(i);
    bindings[i] = bind_points_to_mesh(
        std::vector<Float3>(learned.begin() + i * n,
                            learned.begin() + (i + 1) * n),
        values<Float3>(field(dataset, vk.c_str()), at::kFloat),
        values<Face>(field(dataset, fk.c_str()), at::kInt), 24);
  }
  int start =
      array_tensor(field(dataset, "source_racket_face_start")).item<int>();
  auto ranges =
      values<int32_t>(field(dataset, "robot_racket_face_ranges"), at::kInt);
  std::vector<uint8_t> source(n), target(n), matched(n);
  size_t ns = 0, nt = 0, nm = 0;
  for (size_t i = 0; i < n; ++i) {
    source[i] = bindings[0].face_ids[i] >= start;
    for (size_t j = 0; j + 1 < ranges.size(); j += 2)
      target[i] |= bindings[1].face_ids[i] >= ranges[j] &&
                   bindings[1].face_ids[i] < ranges[j + 1];
    matched[i] = source[i] && target[i];
    ns += source[i];
    nt += target[i];
    nm += matched[i];
  }
  std::array<std::vector<Float3>, 4> clouds{
      grounded({targets.begin(), targets.begin() + input_n}, -3.6),
      grounded(bindings[0].points, -1.2),
      grounded({targets.begin() + input_n, targets.begin() + 2 * input_n}, 1.2),
      grounded(bindings[1].points, 3.6)};
  using Color = std::array<uint8_t, 3>;
  std::vector<Color> colors(n);
  auto minimum = bindings[0].points.at(0), maximum = minimum;
  for (auto &v : bindings[0].points)
    for (int k = 0; k < 3; ++k) {
      minimum[k] = std::min(minimum[k], v[k]);
      maximum[k] = std::max(maximum[k], v[k]);
    }
  double gain[3] = {2.5, 1.7, 2.};
  for (size_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) {
      float normalized = (bindings[0].points[i][k] - minimum[k]) /
                         std::max(maximum[k] - minimum[k], float(1e-8));
      float centered = normalized - .5f;
      double mapped = std::clamp(double(centered) * gain[k] + .5, 0., 1.);
      colors[i][k] = uint8_t(
          std::clamp(std::nearbyint(mapped * 5.) / 5. * 255., 0., 255.));
    }
  std::array<std::vector<Color>, 4> allcolors{
      std::vector<Color>(input_n, {93, 157, 205}), colors,
      std::vector<Color>(input_n, {135, 148, 161}), colors};
  auto highlight = allcolors;
  highlight[1].assign(n, {104, 112, 122});
  highlight[3] = highlight[1];
  for (size_t i = 0; i < n; ++i)
    if (source[i]) {
      highlight[1][i] = {232, 54, 64};
      highlight[3][i] = target[i] ? Color{232, 54, 64} : Color{255, 170, 35};
    }
  fs::create_directories(output);
  for (auto name : {"index.html", "app.js"})
    fs::copy_file(root / "static/adapt_correspondence_viewer" / name,
                  output / name, fs::copy_options::overwrite_existing);
  Value specs = Value::array();
  const char *names[] = {"source_input", "source_learned", "g1_input",
                         "g1_learned"};
  for (int i = 0; i < 4; ++i) {
    std::string label = names[i];
    auto positions = label + "_positions.f32", color = label + "_colors.u8",
         hi = label + "_highlight_colors.u8";
    binary(output / positions, clouds[i]);
    binary(output / color, allcolors[i]);
    binary(output / hi, highlight[i]);
    auto spec = Value::object();
    spec.set("name", Value::string(label));
    spec.set("kind", Value::string(i % 2 ? "learned" : "input"));
    spec.set("positions", Value::string(positions));
    spec.set("colors", Value::string(color));
    spec.set("highlight_colors", Value::string(hi));
    specs.items.push_back(spec);
  }
  std::vector<Float3> lines;
  for (size_t i = 0; i < n; ++i)
    if (source[i]) {
      lines.push_back(clouds[1][i]);
      lines.push_back(clouds[3][i]);
    }
  binary(output / "racket_correspondence_lines.f32", lines);
  Value manifest = Value::object();
  manifest.set("title", Value::string("AdaPT body+racket correspondence"));
  manifest.set("clouds", specs);
  manifest.set("racket_lines",
               Value::string("racket_correspondence_lines.f32"));
  auto train =
      config_section(config_section(config, "correspondence"), "train");
  auto device = train.find("device");
  std::string device_text = !device                               ? "auto"
                            : device->kind == Value::Kind::String ? device->text
                            : device->kind == Value::Kind::Null   ? "None"
                            : device->kind == Value::Kind::Bool
                                ? (device->boolean ? "True" : "False")
                                : device->json();
  manifest.set("device", Value::string(device_text));
  auto epochs = train.find("epochs");
  int64_t epoch_count = 500;
  if (epochs) {
    if (epochs->kind == Value::Kind::Null)
      throw Error("TypeError", "int() argument must not be None");
    if (epochs->kind == Value::Kind::Float) {
      if (!std::isfinite(epochs->real))
        throw Error("ValueError", "cannot convert non-finite float to integer");
      epoch_count = int64_t(epochs->real);
    } else if (epochs->kind == Value::Kind::Bool)
      epoch_count = epochs->boolean;
    else {
      size_t consumed = 0;
      epoch_count = std::stoll(epochs->text, &consumed);
      if (epochs->text.find_first_not_of(" \t\r\n\f\v", consumed) !=
          std::string::npos)
        throw Error("ValueError", "invalid literal for int(): " + epochs->text);
    }
  }
  manifest.set("epochs", Value::integer(std::to_string(epoch_count)));
  auto integer = [&](const char *k, int64_t v) {
    manifest.set(k, Value::integer(std::to_string(v)));
  };
  integer("source_racket_samples",
          array_tensor(field(dataset, "source_racket_sample_count"))
              .item<int64_t>());
  integer("target_racket_samples",
          array_tensor(field(dataset, "robot_racket_sample_count"))
              .item<int64_t>());
  integer("source_racket_slots", ns);
  integer("target_racket_slots", nt);
  integer("racket_slot_matches", nm);
  manifest.set("racket_mapping_rate",
               Value::floating(double(nm) / std::max<size_t>(ns, 1)));
  manifest.set(
      "source_bind_error_mean",
      Value::floating(pairwise(bindings[0].errors.data(), n) / float(n)));
  manifest.set(
      "target_bind_error_mean",
      Value::floating(pairwise(bindings[1].errors.data(), n) / float(n)));
  std::ofstream out(output / "manifest.json");
  out << manifest.json() << "\n";
  if (!out)
    throw Error("OSError", "Could not write viewer manifest");
  save_result_npz(
      output / "racket_correspondence_analysis.npz",
      {{"source_racket_slot_mask", array(source, "|b1")},
       {"target_racket_slot_mask", array(target, "|b1")},
       {"matched_racket_slot_mask", array(matched, "|b1")},
       {"source_binding_face_ids", array(bindings[0].face_ids, "<i4")},
       {"target_binding_face_ids", array(bindings[1].face_ids, "<i4")},
       {"source_binding_errors", array(bindings[0].errors, "<f4")},
       {"target_binding_errors", array(bindings[1].errors, "<f4")}},
      true);
  std::cout << "[AdaPTCorrVis] exported " << output
            << "; source racket slots=" << ns << ", mapped=" << nm << "\n";
  return output;
}
} // namespace umr
