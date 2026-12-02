#include "umr/hsi_result.hpp"
#include "umr/hsi_motion.hpp"
#include "umr/hsi_source.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <set>
namespace umr {
namespace fs = std::filesystem;
namespace {
const std::set<std::string> fields{"qpos",
                                   "fps",
                                   "frame_ids",
                                   "robot_xml",
                                   "robot_name",
                                   "robot_joint_names",
                                   "source_data",
                                   "source_sequence_key",
                                   "source_format",
                                   "smpl_scale",
                                   "ground_z",
                                   "zero_source_finger_pose",
                                   "source_object_dir",
                                   "noitom_output_up",
                                   "noitom_convert_y_up",
                                   "noitom_ground_align",
                                   "noitom_floor_y",
                                   "noitom_ground_offset"};
std::string format(const fs::path &p) {
  auto k = hsi_dataset_kind(p);
  return k == "hiphi"     ? "hiphi_smplx"
         : k == "hsi_hoi" ? "hsi_hoi_smplx"
                          : k + "_hsi_hoi_smplx";
}
Value get(const Value &v, const char *k, Value fallback = {}) {
  auto p = v.find(k);
  return p ? *p : fallback;
}
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? v.boolean
                                       : std::stod(v.text);
}
void set(Cache &cache, std::string k, Array v) {
  for (auto &[key, value] : cache)
    if (key == k) {
      value = std::move(v);
      return;
    }
  cache.emplace_back(std::move(k), std::move(v));
}
} // namespace
void patch_hsi_result(const fs::path &file, const Value &config,
                      const std::string &key, const fs::path &source,
                      const fs::path &object_dir) {
  auto motion = load_hsi_motion(source);
  auto object = config_section(config_section(config, "hsi_hoi"), "object");
  auto objects = object_dir.empty() ? source : object_dir;
  discover_hsi_objects(objects);
  auto cache = load_cache(file);
  std::erase_if(cache, [](auto &v) { return !fields.contains(v.first); });
  for (auto &[k, v] : std::vector<std::pair<std::string, std::string>>{
           {"source_data", fs::weakly_canonical(source).string()},
           {"source_object_dir", objects.string()},
           {"source_sequence_key", key},
           {"source_format", format(source)},
           {"noitom_output_up", motion.output_up}})
    set(cache, k, unicode_scalar(v));
  for (auto &[k, fallback] : std::vector<std::pair<std::string, bool>>{
           {"convert_y_up", true}, {"ground_align", false}})
    set(cache, "noitom_" + k,
        make_array(
            "|b1", {1}, false,
            {std::byte(
                get(object, k.c_str(), Value::logical(fallback)).truth())}));
  for (auto k : {"floor_y", "ground_offset"})
    set(cache, std::string("noitom_") + k,
        tensor_array(
            at::tensor({float(number(get(object, k, Value::floating(0.))))})));
  save_result_npz(file, cache, true);
}
bool hsi_result_compatible(const fs::path &file, const Value &config,
                           const fs::path &motion_file, const std::string &key,
                           const fs::path &source) {
  if (!fs::exists(file) || !fs::exists(motion_file))
    return false;
  try {
    auto cache = load_cache(file);
    std::set<std::string> found;
    for (auto &[k, v] : cache) {
      found.insert(k);
      if (!fields.contains(k))
        return false;
    }
    for (auto k : {"qpos", "fps", "frame_ids", "robot_xml", "source_data",
                   "source_sequence_key", "source_format"})
      if (!found.contains(k))
        return false;
    auto array = [&](const char *k) -> const Array & {
      for (auto &[name, v] : cache)
        if (name == k)
          return v;
      throw Error("KeyError", k);
    };
    if (unicode_scalar_text(array("source_sequence_key")) != key ||
        unicode_scalar_text(array("source_format")) != format(source))
      return false;
    auto motion = load_cache_fields(motion_file, {"poses", "pose_aa"});
    int64_t total = -1;
    for (auto &[k, v] : motion)
      if (k == "poses" || (k == "pose_aa" && total < 0))
        total = v.shape.at(0);
    if (total >= 0) {
      auto m = config_section(config, "motion");
      auto integer = [&](const char *k, int64_t d) {
        return int64_t(number(get(m, k, Value::integer(std::to_string(d)))));
      };
      auto start = integer("start", 0), end = integer("end", -1),
           stride = std::max<int64_t>(1, integer("stride", 1)),
           maximum = integer("max_frames", 0);
      end = end < 0 ? total : std::min(end, total);
      auto count = end <= start ? 0 : (end - start - 1) / stride + 1;
      if (maximum > 0)
        count = std::min(count, maximum);
      if (array("qpos").shape.at(0) != size_t(count))
        return false;
    }
    auto stamp = fs::last_write_time(file);
    if (fs::is_regular_file(source)) {
      if (fs::last_write_time(source) > stamp)
        return false;
    } else if (fs::is_directory(source))
      for (auto &e : fs::directory_iterator(source))
        if (e.is_regular_file() && e.last_write_time() > stamp)
          return false;
    return true;
  } catch (const std::exception &) {
    return false;
  }
}
} // namespace umr
