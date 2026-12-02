#include "umr/segments.hpp"
#include "umr/pickle.hpp"
#include "umr/random.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
namespace umr {
namespace {
std::vector<Segment> defaults() {
  return {{"rightHand", 1, 15, 10, 1},      {"rightUpLeg", 2, 25, 10, 5},
          {"leftArm", 3, 15, 10, 5},        {"head", 4, 20, 1, 1},
          {"leftLeg", 5, 20, 10, 5},        {"leftFoot", 6, 30, 10, 1},
          {"torso", 7, 50, 20, 5},          {"rightFoot", 8, 30, 10, 1},
          {"rightArm", 9, 15, 10, 5},       {"leftHand", 10, 15, 10, 1},
          {"rightLeg", 11, 20, 10, 5},      {"leftForeArm", 12, 8, 10, 5},
          {"rightForeArm", 13, 8, 10, 5},   {"leftUpLeg", 14, 25, 10, 5},
          {"hips", 15, 40, 20, 0},          {"leftShoulder", 16, 30, 0, .5},
          {"rightShoulder", 17, 30, 0, .5}, {"leftUpperArm", 18, 30, 0, .1},
          {"rightUpperArm", 19, 30, 0, .1}};
}
double number(const Value &v, const char *key, double fallback) {
  auto *p = v.find(key);
  if (!p)
    return fallback;
  if (p->kind == Value::Kind::Float)
    return p->real;
  if (p->kind == Value::Kind::Bool)
    return p->boolean;
  return std::stod(p->text);
}
std::string text(const Value &v, const char *key, std::string fallback) {
  auto *p = v.find(key);
  return p ? p->text : fallback;
}
} // namespace
BodySegments::BodySegments() : segments_(defaults()) {}
void BodySegments::configure(const Value &config) {
  auto *solver = config.find("solver");
  auto *body = solver ? solver->find("body_segment") : nullptr;
  Value empty = Value::object();
  if (!body)
    body = &empty;
  auto schema = text(*body, "schema", "smplx_55_to_19_upper_arm_v1");
  segments_ = defaults();
  // The HSI module deliberately disables arm/shoulder normal costs before
  // applying explicit per-segment overrides. Its defaults differ from base.
  if (text(*body, "module", "") == "retarget_body_segment_surface_hoi_hsi")
    for (auto &segment : segments_)
      if (segment.name == "leftArm" || segment.name == "rightArm" ||
          segment.name == "leftForeArm" || segment.name == "rightForeArm" ||
          segment.name == "leftShoulder" || segment.name == "rightShoulder" ||
          segment.name == "leftUpperArm" || segment.name == "rightUpperArm")
        segment.normal_cost = 0.;
  if (schema == "17" || schema == "smplx_55_to_17_body_segments")
    segments_.resize(17);
  else if (schema != "19" && schema != "smplx_55_to_19_upper_arm_v1")
    throw Error("ValueError", "Unknown body segment schema: " + schema);
  if (auto *split = body->find("upper_arm_split");
      split && split->kind != Value::Kind::Null) {
    splits_.clear();
    if (split->find("ratio_start") || split->find("ratio_end")) {
      double start = number(*split, "ratio_start", 0),
             end = number(*split, "ratio_end", .3);
      splits_ = {{"leftArm", "leftUpperArm", start, end},
                 {"rightArm", "rightUpperArm", start, end}};
    } else
      for (auto &[name, value] : split->entries)
        splits_.push_back({name, text(value, "target", ""),
                           number(value, "ratio_start", 0),
                           number(value, "ratio_end", .3)});
  }
  bool adapt =
      text(*body, "module", "") == "retarget_body_segment_surface_adapt";
  if (auto *cost = body->find("cost_config");
      cost && cost->kind != Value::Kind::Null)
    for (auto &[name, value] : cost->entries) {
      auto it = std::find_if(segments_.begin(), segments_.end(),
                             [&](const Segment &s) { return s.name == name; });
      if (it == segments_.end())
        throw Error("KeyError", "Unknown body segment: " + name);
      it->samples = int(number(value, "sample_slots", 0));
      it->point_cost = number(value, "point_cost", 0);
      it->normal_cost = number(value, "normal_cost", 0);
    }
  // Base validation precedes the AdaPT wrapper's racket installation.
  if (adapt)
    segments_.push_back({"racket", 20, 50, 0., 5.});
}
std::vector<int>
BodySegments::label_soma_nearest(const std::vector<Float3> &points,
                                 const std::vector<Float3> &joints,
                                 const std::vector<std::string> &names) const {
  if (joints.size() != names.size())
    throw Error("ValueError", "SOMA template joints/names mismatch");
  std::vector<Vec3> v, p;
  for (auto x : joints)
    v.push_back({x[0], x[1], x[2]});
  for (auto x : points)
    p.push_back({x[0], x[1], x[2]});
  auto nearest = KDTree(v).query(p, 1);
  std::vector<int> labels;
  for (auto name : names) {
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    std::string side = name.starts_with("left")    ? "left"
                       : name.starts_with("right") ? "right"
                                                   : "",
                part;
    if (!side.empty()) {
      if (name.find("hand") != std::string::npos)
        part = side + "Hand";
      else if (name.find("forearm") != std::string::npos)
        part = side + "ForeArm";
      else if (name.find("shoulder") != std::string::npos)
        part = side + "Shoulder";
      else if (name.find("arm") != std::string::npos)
        part = side + "UpperArm";
      else if (name.find("shin") != std::string::npos)
        part = side + "Leg";
      else if (name.find("foot") != std::string::npos ||
               name.find("toe") != std::string::npos)
        part = side + "Foot";
      else if (name.find("leg") != std::string::npos)
        part = side + "UpLeg";
    }
    if (part.empty()) {
      for (auto token : {"head", "neck", "jaw", "eye"})
        if (name.find(token) != std::string::npos)
          part = "head";
      if (part.empty())
        part = name == "root" || name == "hips" || name == "pelvis" ? "hips"
                                                                    : "torso";
    }
    auto it = std::find_if(segments_.begin(), segments_.end(),
                           [&](const auto &s) { return s.name == part; });
    if (it == segments_.end())
      throw Error("KeyError", part);
    labels.push_back(it->id);
  }
  std::vector<int> out;
  for (auto i : nearest)
    out.push_back(labels.at(i));
  return out;
}
std::vector<int> BodySegments::label_slots(const std::vector<int> &faces,
                                           const MeshBinding &binding) const {
  std::vector<int> out;
  for (auto id : binding.face_ids)
    out.push_back(faces.at(id));
  if (segments_.size() == 17)
    return out;
  if (binding.points.size() != out.size())
    throw Error("ValueError", "slot_points length mismatch");
  for (auto &split : splits_) {
    auto id = [&](const std::string &name) {
      for (auto &s : segments_)
        if (s.name == name)
          return s.id;
      return 0;
    };
    int source = id(split.source), target = id(split.target);
    if (source < 1 || source > 17)
      throw Error("KeyError", split.source);
    if (!target)
      continue;
    std::vector<size_t> candidates;
    for (size_t i = 0; i < out.size(); ++i)
      if (out[i] == source)
        candidates.push_back(i);
    if (candidates.empty())
      continue;
    float low = std::abs(binding.points[candidates[0]][0]), high = low;
    for (auto i : candidates) {
      float value = std::abs(binding.points[i][0]);
      low = std::min(low, value);
      high = std::max(high, value);
    }
    for (auto i : candidates) {
      float lateral = std::abs(binding.points[i][0]);
      float ratio = double(high) <= double(low) + 1e-8
                        ? 0.f
                        : (lateral - low) / float(double(high) - double(low));
      if (ratio >= float(split.start) && ratio <= float(split.end))
        out[i] = target;
    }
  }
  return out;
}
std::vector<int> BodySegments::sample(const std::vector<int> &parts,
                                      uint64_t seed) const {
  Pcg64 rng(seed);
  std::vector<int> out;
  for (auto &s : segments_) {
    std::vector<int> candidates;
    for (size_t i = 0; i < parts.size(); ++i)
      if (parts[i] == s.id)
        candidates.push_back(i);
    if (candidates.empty() || s.samples <= 0)
      continue;
    if (size_t(s.samples) >= candidates.size())
      out.insert(out.end(), candidates.begin(), candidates.end());
    else
      for (auto index : rng.choice(candidates.size(), s.samples))
        out.push_back(candidates[index]);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}
std::vector<double> BodySegments::costs(const std::vector<int> &parts,
                                        bool normal) const {
  std::vector<double> out(parts.size());
  for (auto &s : segments_)
    for (size_t i = 0; i < parts.size(); ++i)
      if (parts[i] == s.id)
        out[i] = normal ? s.normal_cost : s.point_cost;
  return out;
}
std::vector<int>
load_smplx_face_parts(const std::filesystem::path &segmentation,
                      const std::filesystem::path &mapping) {
  std::vector<int> map{15, 14, 2,  7,  5,  11, 7,  6,  8,  7,  6,  8,  4,  16,
                       17, 4,  3,  9,  12, 13, 10, 1,  4,  4,  4,  10, 10, 10,
                       10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 1,  1,
                       1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1};
  if (!mapping.empty()) {
    std::ifstream f(mapping);
    if (!f)
      throw Error("FileNotFoundError", mapping.string());
    std::string bytes{std::istreambuf_iterator<char>(f), {}};
    auto config = parse_json(bytes);
    auto *m = config.find("segm_id_to_class_id");
    if (!m)
      throw Error("KeyError", "segm_id_to_class_id");
    int maximum = -1;
    for (auto &[k, v] : m->entries)
      maximum = std::max(maximum, std::stoi(k));
    map.assign(maximum + 1, 0);
    for (auto &[k, v] : m->entries)
      map.at(std::stoi(k)) = std::stoi(v.text);
  }
  auto root = read_pickle(segmentation);
  auto value = root->find("segm");
  if (!value || !value->array)
    throw Error("ValueError",
                "SMPL-X segmentation pkl must contain array segm");
  auto &a = *value->array;
  std::vector<int> out;
  for (size_t i = 0; i < a.nbytes / a.itemsize; ++i) {
    int id;
    if (a.dtype == "<i8")
      id = static_cast<int>(reinterpret_cast<const int64_t *>(a.data)[i]);
    else if (a.dtype == "<i4")
      id = reinterpret_cast<const int32_t *>(a.data)[i];
    else
      throw Error("ValueError", "unsupported segmentation label dtype");
    if (id < 0)
      id += map.size();
    out.push_back(map.at(id));
  }
  if (out.empty())
    throw Error("ValueError", "SMPL-X segmentation has no face labels");
  return out;
}
} // namespace umr
