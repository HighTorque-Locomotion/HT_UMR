#include "umr/character_arguments.hpp"
#ifdef UMR_CHARACTER_SEGMENTS
#include "umr/character_segments.hpp"
#endif
#include <map>
namespace umr {
namespace {
Value get(const Value &v, const char *key, Value fallback = {}) {
  auto *p = v.find(key);
  return p ? *p : fallback;
}
Value eval(const Value &v, const std::map<std::string, Value> &sections) {
  if (v.kind != Value::Kind::Object || !v.find("section"))
    return v;
  auto *p = sections.at(v.find("section")->text).find(v.find("key")->text);
  return p ? *p : eval(*v.find("fallback"), sections);
}
bool boolean(Value v, bool fallback) {
  if (v.kind == Value::Kind::Null)
    return fallback;
  if (v.kind != Value::Kind::String)
    return v.truth();
  auto s = v.text;
  for (char &c : s)
    c = std::tolower(static_cast<unsigned char>(c));
  auto start = s.find_first_not_of(" \t\r\n"),
       end = s.find_last_not_of(" \t\r\n");
  s = start == std::string::npos ? "" : s.substr(start, end - start + 1);
  return !s.empty() && s != "0" && s != "false" && s != "no" && s != "off";
}
} // namespace
Value parse_character_arguments(const std::vector<std::string> &cli,
                                const std::filesystem::path &root) {
  static auto schema = parse_json(
#include "umr/character_argument_schema.inc"
  );
  auto out = parse_schema_arguments(cli, schema),
       config = load_config(out.find("config")->text, root);
  out.set("config_data", config);
#ifdef UMR_CHARACTER_SEGMENTS
  (void)character_segments(config);
#endif
  auto robot = robot_config(config);
  std::map<std::string, Value> sections{
      {"robot", robot},
      {"source", config_section(config, "source_character")},
      {"motion", config_section(config, "motion")},
      {"corr", config_section(config, "correspondence")},
      {"retarget", config_section(config, "retarget")},
      {"solver", config_section(config, "solver")}};
  auto cfg = config_section(sections.at("solver"), "character_body_segment");
  auto selected =
      get(cfg, "schema", Value::string("mimickit_humanoid_body_v1"));
  if (selected.kind != Value::Kind::String ||
      selected.text != "mimickit_humanoid_body_v1")
    throw Error("ValueError", "Unknown character body segment schema");
  auto set = [&](const std::string &k, Value v) {
    auto *p = out.find(k);
    if (!p || p->kind == Value::Kind::Null)
      out.set(k, v);
  };
  for (auto &entry : schema.find("defaults")->items)
    set(entry.find("dest")->text, eval(*entry.find("value"), sections));
  auto path = [&](const char *dest, Value v, Value fallback = {}) {
    if (v.kind == Value::Kind::Null)
      v = fallback;
    if (v.kind != Value::Kind::Null) {
      if (v.kind != Value::Kind::String)
        throw Error("TypeError", "expected path string");
      v = Value::string(resolve_path(v.text, config, root).string());
    }
    set(dest, v);
  };
  path("data", get(sections.at("motion"), "data"));
  path("source_xml", get(sections.at("source"), "xml"), get(robot, "xml"));
  path("robot_xml", get(robot, "xml"));
  path("slots", get(sections.at("corr"), "slots"));
  auto name = get(robot, "name").text;
  path("out", get(sections.at("retarget"), "out"),
       Value::string((root / ("output/" + name + "_character_retarget/motion_" +
                              name + ".npz"))
                         .string()));
  set("source_height_axis",
      get(sections.at("retarget"), "source_height_axis",
          Value::string(
              boolean(get(sections.at("source"), "to_smpl_frame"), true)
                  ? "y"
                  : "z")));
  set("robot_height_axis",
      get(sections.at("retarget"), "robot_height_axis",
          Value::string(boolean(get(robot, "to_smpl_frame"), true) ? "y"
                                                                   : "z")));
  return out;
}
} // namespace umr
