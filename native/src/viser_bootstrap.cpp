#include "umr/viser_bootstrap.hpp"
namespace umr {
Value viser_bootstrap(const std::string &title, const std::string &run_id,
                      ViserPoint lookat, ViserPoint position) {
  static Value defaults = parse_json(
#include "umr/viser_bootstrap_defaults.inc"
  );
  auto out = Value::array();
  for (auto name : {"bootstrap", "theme", "up"})
    for (auto message : defaults.find(name)->items) {
      if (message.find("run_id"))
        message.set("run_id", Value::string(run_id));
      if (message.find("type")->text == "SetGuiPanelLabelMessage")
        message.set("label", Value::string(title));
      out.items.push_back(message);
    }
  auto camera = [&](const char *type, const char *field, ViserPoint p) {
    auto m = Value::object();
    m.set("type", Value::string(type));
    auto v = Value::array();
    for (auto x : p)
      v.items.push_back(Value::floating(x));
    m.set(field, v);
    m.set("initial", Value::logical(true));
    out.items.push_back(m);
  };
  camera("SetCameraLookAtMessage", "look_at", lookat);
  camera("SetCameraPositionMessage", "position", position);
  camera("SetCameraUpDirectionMessage", "position", {0, 0, 1});
  return out;
}
} // namespace umr
