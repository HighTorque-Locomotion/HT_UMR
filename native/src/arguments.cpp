#include "umr/arguments.hpp"
#include <algorithm>
#include <map>
namespace umr {
namespace {
const char *schema_text =
#include "umr/argument_schema.inc"
    ;
std::string string(const Value &v) {
  if (v.kind == Value::Kind::String)
    return v.text;
  if (v.kind == Value::Kind::Null)
    return "None";
  if (v.kind == Value::Kind::Bool)
    return v.boolean ? "True" : "False";
  return v.json();
}
Value get(const Value &v, const std::string &key, Value fallback = {}) {
  auto *p = v.find(key);
  return p ? *p : fallback;
}
Value evaluate(const Value &expression,
               const std::map<std::string, Value> &sections) {
  if (expression.kind != Value::Kind::Object || !expression.find("section"))
    return expression;
  auto &s = sections.at(expression.find("section")->text);
  auto *p = s.find(expression.find("key")->text);
  return p ? *p : evaluate(*expression.find("fallback"), sections);
}
} // namespace
Value parse_schema_arguments(const std::vector<std::string> &argv,
                             const Value &schema) {
  Value out = Value::object();
  std::map<std::string, const Value *> flags;
  for (auto &spec : schema.find("flags")->items) {
    auto dest = spec.find("dest")->text;
    if (!out.find(dest)) {
      Value value = *spec.find("default");
      auto action = spec.find("action")->text;
      if (value.kind == Value::Kind::Null && dest == "force_no_floating_root")
        value = Value::logical(false);
      if (value.kind == Value::Kind::Null &&
          dest == "prepare_source_cache_only")
        value = Value::logical(false);
      out.set(dest, value);
    }
    for (auto &flag : spec.find("flags")->items)
      flags[flag.text] = &spec;
  }
  // argparse installs help independently of required arguments/default loading.
  auto help = Value::object(), help_flags = Value::array();
  help_flags.items = {Value::string("-h"), Value::string("--help")};
  help.set("flags", help_flags);
  help.set("action", Value::string("help"));
  flags["-h"] = &help;
  flags["--help"] = &help;
  for (size_t i = 0; i < argv.size(); ++i) {
    auto flag = argv[i];
    std::string supplied;
    bool equals = false;
    auto eq = flag.find('=');
    if (eq != std::string::npos) {
      supplied = flag.substr(eq + 1);
      flag.resize(eq);
      equals = true;
    }
    auto it = flags.find(flag);
    if (it == flags.end()) {
      const Value *match = nullptr;
      for (auto &[name, spec] : flags)
        if (name.starts_with(flag)) {
          if (match && match != spec)
            throw Error("ArgumentError", "ambiguous option: " + flag);
          match = spec;
        }
      if (!match)
        throw Error("ArgumentError", "unrecognized arguments: " + flag);
      it = flags.find(match->find("flags")->items[0].text);
    }
    auto &spec = *it->second;
    auto action = spec.find("action")->text;
    if (action == "help") {
      if (equals)
        throw Error("ArgumentError", "ignored explicit argument: " + flag);
      std::string usage =
          "Options:\n  -h, --help  show this help message and exit\n";
      for (const auto &option : schema.find("flags")->items) {
        usage += "  ";
        for (size_t k = 0; k < option.find("flags")->items.size(); ++k) {
          if (k)
            usage += ", ";
          usage += option.find("flags")->items[k].text;
        }
        auto action_name = option.find("action")->text;
        if (action_name != "store_true" && action_name != "store_false") {
          if (auto *choices = option.find("choices");
              choices && choices->kind == Value::Kind::Array) {
            usage += " {";
            for (size_t k = 0; k < choices->items.size(); ++k) {
              if (k)
                usage += ",";
              usage += string(choices->items[k]);
            }
            usage += "}";
          } else
            usage += " " + option.find("dest")->text;
        }
        if (get(option, "required").truth())
          usage += " (required)";
        usage += '\n';
      }
      throw Error("HelpRequested", usage);
    }
    Value value;
    if (action == "store_true" || action == "store_false") {
      if (equals)
        throw Error("ArgumentError", "ignored explicit argument: " + flag);
      value = Value::logical(action == "store_true");
    } else {
      if (!equals) {
        if (++i >= argv.size())
          throw Error("ArgumentError", "expected one argument: " + flag);
        supplied = argv[i];
      }
      auto convert = [&](const std::string &supplied) {
        Value value;
        auto type = spec.find("type")->text;
        if (type == "int") {
          size_t n = 0;
          auto integer = std::stoll(supplied, &n);
          if (n != supplied.size())
            throw Error("ArgumentError", "invalid int value");
          value = Value::integer(std::to_string(integer));
        } else if (type == "float") {
          size_t n = 0;
          double number = std::stod(supplied, &n);
          if (n != supplied.size())
            throw Error("ArgumentError", "invalid float value");
          value = Value::floating(number);
        } else
          value = Value::string(supplied);
        auto *choices = spec.find("choices");
        if (choices->kind == Value::Kind::Array &&
            std::none_of(
                choices->items.begin(), choices->items.end(),
                [&](const Value &v) { return v.json() == value.json(); }))
          throw Error("ArgumentError", "invalid choice: " + supplied);
        return value;
      };
      auto nargs = spec.find("nargs");
      if (nargs && nargs->kind == Value::Kind::Integer) {
        auto count = std::stoul(nargs->text);
        if (count == 0 || (equals && count != 1))
          throw Error("ArgumentError", "expected multiple arguments: " + flag);
        value = Value::array();
        value.items.push_back(convert(supplied));
        for (size_t j = 1; j < count; ++j) {
          if (++i >= argv.size())
            throw Error("ArgumentError",
                        "expected multiple arguments: " + flag);
          value.items.push_back(convert(argv[i]));
        }
      } else if (nargs && nargs->kind == Value::Kind::String &&
                 nargs->text == "+") {
        value = Value::array();
        value.items.push_back(convert(supplied));
        while (i + 1 < argv.size() && !argv[i + 1].starts_with('-'))
          value.items.push_back(convert(argv[++i]));
      } else {
        value = convert(supplied);
      }
    }
    if (action == "append") {
      auto *previous = out.find(spec.find("dest")->text);
      if (previous->kind == Value::Kind::Null)
        *previous = Value::array();
      previous->items.push_back(std::move(value));
    } else
      out.set(spec.find("dest")->text, value);
  }
  for (auto &spec : schema.find("flags")->items)
    if (spec.find("required")->truth() &&
        out.find(spec.find("dest")->text)->kind == Value::Kind::Null)
      throw Error("ArgumentError",
                  "required argument: " + spec.find("flags")->items[0].text);
  return out;
}
Value parse_retarget_arguments(const std::vector<std::string> &argv,
                               const std::filesystem::path &root) {
  auto schema = parse_json(schema_text);
  auto out = parse_schema_arguments(argv, schema);
  auto config = load_config(out.find("config")->text, root);
  out.set("config_data", config);
  auto robot = robot_config(config);
  std::map<std::string, Value> sections{
      {"config", config},
      {"robot", robot},
      {"motion", config_section(config, "motion")},
      {"corr", config_section(config, "correspondence")},
      {"retarget", config_section(config, "retarget")},
      {"solver", config_section(config, "solver")}};
  auto body = config_section(sections.at("solver"), "body_segment");
  auto module = string(
      get(body, "module", Value::string("retarget_body_segment_surface")));
  if (module != "retarget_body_segment_surface" &&
      module != "retarget_body_segment_surface_hoi_hsi" &&
      module != "retarget_body_segment_surface_adapt")
    throw Error("ValueError", "Unsupported body-segment module: " + module);
  out.set("body_segment_module", Value::string(module));
  auto selected =
      string(get(body, "schema", Value::string("smplx_55_to_19_upper_arm_v1")));
  if (selected == "17")
    selected = "smplx_55_to_17_body_segments";
  if (selected == "19")
    selected = "smplx_55_to_19_upper_arm_v1";
  if (selected != "smplx_55_to_17_body_segments" &&
      selected != "smplx_55_to_19_upper_arm_v1")
    throw Error("ValueError", "Unknown body segment schema: " + selected);
  out.set("body_segment_schema", Value::string(selected));
  auto set_default = [&](const std::string &key, Value value) {
    if (!out.find(key) || out.find(key)->kind == Value::Kind::Null)
      out.set(key, std::move(value));
  };
  for (auto &entry : schema.find("defaults")->items)
    set_default(entry.find("dest")->text,
                evaluate(*entry.find("value"), sections));
  auto path = [&](const char *dest, const Value &section, const char *key,
                  const std::string &fallback) {
    auto value = get(section, key);
    if (value.kind == Value::Kind::Null)
      value = Value::string(fallback);
    set_default(dest, Value::string(
                          resolve_path(string(value), config, root).string()));
  };
  path("data", sections.at("motion"), "data",
       (root / "sample_data/smpl_motion_sample.pkl").string());
  path("smplx_model_dir", config, "smplx_model_dir", "smpl");
  path("robot_xml", robot, "xml", "");
  path("slots", sections.at("corr"), "slots",
       (root / "output/correspondence_template_residual_ae_reference_tuned/"
               "correspondence_slots_final.npz")
           .string());
  auto name = string(get(robot, "name"));
  path("out", sections.at("retarget"), "out",
       (root / ("output/" + name + "_retarget/smpl_motion_" + name + ".npz"))
           .string());
  return out;
}
Value parse_training_arguments(const std::vector<std::string> &argv) {
  const char *schema =
#include "umr/training_argument_schema.inc"
      ;
  return parse_schema_arguments(argv, parse_json(schema));
}
} // namespace umr
