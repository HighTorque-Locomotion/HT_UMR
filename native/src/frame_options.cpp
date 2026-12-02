#include "umr/frame_options.hpp"
#include <algorithm>
#include <cctype>
namespace umr {
FrameOptions frame_options(const Value &v) {
  auto required = [&](const char *name) -> const Value & {
    auto *p = v.find(name);
    if (!p)
      throw std::invalid_argument(std::string("missing frame option: ") + name);
    return *p;
  };
  auto real = [&](const char *name) {
    auto &a = required(name);
    return a.kind == Value::Kind::Float ? a.real : std::stod(a.text);
  };
  auto integer = [&](const char *name) { return static_cast<int>(real(name)); };
  auto boolean = [&](const char *name) { return required(name).truth(); };
  FrameOptions o;
  if (auto *backend = v.find("native_legacy_backend")) {
    o.legacy_geometry = backend->text == "cpp" || backend->text == "cpp_core";
    o.legacy_core = backend->text == "cpp_core";
  }
#define REAL(field, key) o.field = real(key)
#define INT(field, key) o.field = integer(key)
#define BOOL(field, key) o.field = boolean(key)
  INT(iterations, "iters");
  REAL(damping, "damping");
  REAL(smooth, "smooth_cost");
  REAL(temporal_smooth, "temporal_smooth_cost");
  REAL(self_contact_cost, "self_contact_map_cost");
  REAL(ground_cost, "ground_contact_map_cost");
  REAL(anchor_cost, "ground_contact_anchor_cost");
  REAL(ground_contact_threshold, "ground_contact_map_threshold");
  INT(ground_contact_maximum, "ground_contact_map_max_points");
  REAL(object_cost, "object_contact_map_cost");
  REAL(object_threshold, "object_contact_map_threshold");
  INT(object_maximum, "object_contact_map_max_points");
  REAL(max_dq, "max_dq");
  REAL(local_radius, "global_step_size");
  REAL(root_translation_max, "root_max_translation_dq");
  REAL(root_rotation_max, "root_max_rotation_dq");
  REAL(root_translation_radius, "root_global_translation_step_size");
  REAL(root_rotation_radius, "root_global_rotation_step_size");
  BOOL(ground_hard, "ground_penetration_hard_constraint");
  auto mode = required("ground_penetration_hard_constraint_mode").text;
  o.ground_all = mode == "surface_slots_all";
  o.ground_collision = mode == "mujoco_collision";
  if (o.ground_hard && mode != "surface_slots" && mode != "surface_slots_all" &&
      mode != "mujoco_collision")
    o.ground_hard = false;
  REAL(ground_margin, "ground_penetration_margin");
  REAL(ground_threshold, "ground_penetration_threshold");
  INT(ground_maximum, "ground_penetration_max_points");
  o.ground_slack = boolean("ground_penetration_hard_slack")
                       ? real("ground_penetration_hard_slack_cost")
                       : 0.;
  REAL(self_penetration_cost, "robot_self_penetration_cost");
  REAL(self_tolerance, "robot_self_penetration_tolerance");
  REAL(self_margin, "robot_self_penetration_margin");
  REAL(self_threshold, "collision_threshold");
  BOOL(self_hard, "robot_self_penetration_hard_constraint");
  o.self_slack = boolean("robot_self_penetration_hard_slack")
                     ? real("robot_self_penetration_hard_slack_cost")
                     : 0.;
  REAL(object_penetration_cost, "robot_object_penetration_soft_cost");
  REAL(object_margin, "robot_object_margin");
  REAL(object_collision_threshold, "robot_object_threshold");
  INT(object_max_pairs, "robot_object_max_pairs");
  BOOL(object_hard, "robot_object_hard_constraint");
  o.object_slack = boolean("robot_object_hard_slack")
                       ? real("robot_object_hard_slack_cost")
                       : 0.;
  auto flags = [&](const char *key, bool allow_off) {
    std::string text = required(key).text;
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char x) { return std::tolower(x); });
    if (text == "box")
      return std::pair{true, false};
    if (text == "l2")
      return std::pair{false, true};
    if (text == "box_l2")
      return std::pair{true, true};
    if (allow_off && (text == "off" || text == "none" || text == "unlimited"))
      return std::pair{false, false};
    throw std::invalid_argument(std::string("Unsupported ") + key + "=" + text);
  };
  auto local = flags("step_limit_mode", false),
       root = flags("root_step_limit_mode", true);
  o.local_box = local.first;
  o.local_l2 = local.second;
  o.root_box = root.first;
  o.root_l2 = root.second;
#undef REAL
#undef INT
#undef BOOL
  return o;
}
} // namespace umr
