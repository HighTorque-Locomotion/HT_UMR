#include "umr/viser_gui.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <sstream>
namespace umr {
std::string viser_uuid4() {
  std::array<unsigned char, 16> bytes;
  std::ifstream random("/dev/urandom", std::ios::binary);
  if (!random.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
    throw Error("OSError", "Cannot read UUID entropy");
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (size_t i = 0; i < bytes.size(); ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10)
      out << '-';
    out << std::setw(2) << int(bytes[i]);
  }
  return out.str();
}
namespace {
std::atomic<int64_t> global_order{0};
Value prop(const std::string &name, Value value) {
  auto v = Value::object();
  v.set(name, std::move(value));
  return v;
}
std::string escape(const std::string &s) {
  std::string out;
  for (char c : s)
    switch (c) {
    case '&':
      out += "&amp;";
      break;
    case '<':
      out += "&lt;";
      break;
    case '>':
      out += "&gt;";
      break;
    case '\"':
      out += "&quot;";
      break;
    case '\'':
      out += "&#x27;";
      break;
    default:
      out += c;
    }
  return out;
}
} // namespace
std::string ViserGui::add(const std::string &key, const std::string &kind,
                          Value props, Value value,
                          const std::string &container) {
  static Value defaults = parse_json(
#include "umr/viser_gui_defaults.inc"
  );
  auto found = defaults.find(kind);
  if (!found)
    throw Error("ValueError", "Unknown Viser GUI kind: " + kind);
  if (ids.contains(key))
    throw Error("ValueError", "Duplicate GUI key: " + key);
  auto message = *found;
  auto id = viser_uuid4();
  ids[key] = id;
  message.set("uuid", Value::string(id));
  message.set("container_uuid", Value::string(container));
  auto &p = *message.find("props");
  p.set("order", Value::integer(std::to_string(++global_order)));
  for (auto &[k, v] : props.entries)
    p.set(k, v);
  if (message.find("value"))
    message.set("value", value.kind == Value::Kind::Null
                             ? *message.find("value")
                             : value);
  handles_[key] = std::make_shared<Value>(message);
  messages.items.push_back(message);
  if (kind == "markdown") {
    auto update = prop("uuid", Value::string(id));
    update.set("type", Value::string("GuiUpdateMessage"));
    update.set("updates", prop("_markdown", *p.find("_markdown")));
    messages.items.push_back(update);
  }
  return id;
}
bool ViserGui::update(const std::string &key, const std::string &property,
                      Value value) {
  auto &h = *handles_.at(key);
  auto &target = property == "value" ? h : *h.find("props");
  if (property == "value") {
    if (auto old = target.find(property); old &&
                                          old->kind == Value::Kind::Float &&
                                          value.kind == Value::Kind::Integer)
      value = Value::floating(std::stod(value.text));
  }
  const bool dropdown_options =
      h.find("type")->text == "GuiDropdownMessage" && property == "options";
  if (dropdown_options && value.items.empty())
    throw Error("ValueError", "Dropdown requires at least one option.");
  if (auto old = target.find(property);
      !dropdown_options && old && old->json() == value.json())
    return false;
  target.set(property, value);
  // Original create messages share the handle props object until serialized.
  // A value lives outside props and does not mutate the queued create value.
  if (property != "value")
    for (auto &queued : messages.items)
      if (auto id = queued.find("uuid"); id && id->text == ids.at(key))
        if (auto props = queued.find("props"))
          props->set(property, value);
  if (property == "value" && h.find("type")->text == "GuiButtonMessage")
    return true;
  auto m = prop("uuid", Value::string(ids.at(key)));
  m.set("type", Value::string("GuiUpdateMessage"));
  m.set("updates", prop(property, value));
  messages.items.push_back(m);
  if (dropdown_options) {
    auto current = h.find("value")->json();
    if (std::none_of(value.items.begin(), value.items.end(),
                     [&](auto &v) { return v.json() == current; }))
      update(key, "value", value.items.front());
  }
  return true;
}
void ViserGui::playback_panel(const std::string &title, int frames, double fps,
                              bool playing, bool loop, bool follow) {
  std::ostringstream text;
  text << "**" << title << "**  \n"
       << frames << " frames · " << std::fixed << std::setprecision(3) << fps
       << " FPS · MuJoCo kinematics / browser WebGL rendering";
  auto markdown = [&](const char *key, const std::string &s) {
    add(key, "markdown", prop("_markdown", Value::string(s)));
  };
  auto button = [&](const char *key, const char *label,
                    const std::string &folder) {
    add(key, "button", prop("label", Value::string(label)), {}, folder);
  };
  markdown("title", text.str());
  markdown("playback_title", "**Playback**");
  auto folder = add("playback", "folder");
  button("play", playing ? "Pause (Space)" : "Play (Space)", folder);
  button("reset", "Reset (R)", folder);
  button("step_back", "Previous (A)", folder);
  button("step_forward", "Next (D)", folder);
  button("seek_back", "-1 second (Q)", folder);
  button("seek_forward", "+1 second (E)", folder);
  add("frame", "slider_int",
      prop("max", Value::integer(std::to_string(frames - 1))),
      Value::floating(0), folder);
  add("speed", "slider_float", Value::object(), Value::floating(1), folder);
  add("loop", "checkbox", Value::object(), Value::logical(loop), folder);
  markdown("view_title", "**View**");
  folder = add("view", "folder");
  auto camera = prop("label", Value::string(follow ? "Fixed camera (F): ON"
                                                   : "Fixed camera (F): OFF"));
  camera.set("color", follow ? parse_json("[51,122,184]") : Value{});
  add("camera", "button", camera, {}, folder);
  markdown("capture_title", "**Capture**");
  folder = add("capture", "folder");
  button("snapshot", "Snapshot (Ctrl/Cmd+P)", folder);
  button("record", "Record screen (Ctrl+V)", folder);
}
bool ViserGui::receive(const std::string &key, Value value, Value &echo) {
  auto &h = *handles_.at(key);
  auto old = h.find("value");
  if (!old)
    throw Error("AssertionError", "GUI element has no value");
  if (old->kind == Value::Kind::Float) {
    if (value.kind == Value::Kind::Integer)
      value = Value::floating(std::stod(value.text));
    else if (value.kind == Value::Kind::Bool)
      value = Value::floating(value.boolean ? 1. : 0.);
  } else if (old->kind == Value::Kind::Bool)
    value = Value::logical(value.truth());
  bool button = h.find("type")->text == "GuiButtonMessage";
  if (!button && old->json() == value.json())
    return false;
  h.set("value", value);
  echo = {};
  if (!button) {
    echo = prop("uuid", Value::string(ids.at(key)));
    echo.set("type", Value::string("GuiUpdateMessage"));
    echo.set("updates", prop("value", value));
  }
  return true;
}
std::shared_ptr<const Value>
ViserGui::creation_props(const std::string &uuid) const {
  for (const auto &[key, id] : ids)
    if (id == uuid) {
      const auto &handle = handles_.at(key);
      return std::shared_ptr<const Value>(handle, handle->find("props"));
    }
  throw Error("KeyError", "Unknown GUI UUID: " + uuid);
}
void ViserGui::keyboard_shortcuts() {
  std::string script =
#include "umr/viser_keyboard.inc"
      ;
  // json.dumps' default spacing is preserved because srcdoc is observable.
  std::string bindings = "{";
  bool first = true;
  for (auto key : {"play", "reset", "step_back", "step_forward", "seek_back",
                   "seek_forward", "camera", "snapshot", "record"}) {
    if (!first)
      bindings += ", ";
    first = false;
    bindings +=
        Value::string(key).json() + ": " + Value::string(ids.at(key)).json();
  }
  bindings += '}';
  script.replace(script.find("__BINDINGS__"), 12, bindings);
  add("keyboard", "html",
      prop("content",
           Value::string(
               "<iframe title=\"UMR keyboard shortcuts\" tabindex=\"-1\" "
               "style=\"position:absolute;width:1px;height:1px;opacity:0;"
               "pointer-events:none;border:0\" srcdoc=\"" +
               escape(script) + "\"></iframe>")));
}
} // namespace umr

namespace umr {
void ViserGui::result_folder_panel(const std::string &title,
                                   const std::string &directory, bool loop,
                                   bool follow) {
  auto markdown = [&](const char *key, const std::string &text) {
    add(key, "markdown", prop("_markdown", Value::string(text)));
  };
  auto button = [&](const char *key, const char *label,
                    const std::string &folder, bool disabled) {
    auto p = prop("label", Value::string(label));
    p.set("disabled", Value::logical(disabled));
    add(key, "button", p, {}, folder);
  };
  markdown("title", "**" + title + "**  \nBatch folder: `" + directory + "`");
  markdown("status", "No results found. The viewer is ready; run batch "
                     "retargeting, then select **Refresh**.");
  markdown("results_title", "**Results**");
  auto folder = add("results", "folder");
  auto p = prop("label", Value::string("Result clip"));
  p.set("options", parse_json("[\"No results found\"]"));
  p.set("disabled", Value::logical(true));
  add("result", "dropdown", p, Value::string("No results found"), folder);
  button("refresh", "Refresh", folder, false);
  button("previous_clip", "Previous clip", folder, true);
  button("next_clip", "Next clip", folder, true);
  result_scrollbar();
  markdown("playback_title", "**Playback**");
  folder = add("playback", "folder");
  for (auto [key, label] : {std::pair{"play", "Play (Space)"},
                            {"reset", "Reset (R)"},
                            {"step_back", "Previous frame (A)"},
                            {"step_forward", "Next frame (D)"},
                            {"seek_back", "-1 second (Q)"},
                            {"seek_forward", "+1 second (E)"}})
    button(key, label, folder, true);
  p = prop("max", Value::integer("1"));
  p.set("disabled", Value::logical(true));
  add("frame", "slider_int", p, Value::floating(0), folder);
  add("speed", "slider_float", Value::object(), Value::floating(1), folder);
  add("loop", "checkbox", Value::object(), Value::logical(loop), folder);
  markdown("view_title", "**View**");
  folder = add("view", "folder");
  p = prop("label", Value::string(follow ? "Fixed camera (F): ON"
                                         : "Fixed camera (F): OFF"));
  p.set("color", follow ? parse_json("[51,122,184]") : Value{});
  p.set("disabled", Value::logical(true));
  add("camera", "button", p, {}, folder);
  markdown("capture_title", "**Capture**");
  folder = add("capture", "folder");
  button("snapshot", "Snapshot (Ctrl/Cmd+P)", folder, true);
  button("record", "Record screen (Ctrl+V)", folder, true);
}
void ViserGui::result_scrollbar() {
  std::string script =
#include "umr/viser_result_scrollbar.inc"
      ;
  auto token = std::string("__DROPDOWN_UUID__");
  script.replace(script.find(token), token.size(),
                 Value::string(ids.at("result")).json());
  add("result_scrollbar", "html",
      prop(
          "content",
          Value::string(
              "<iframe title=\"UMR result dropdown scrollbar\" tabindex=\"-1\" "
              "style=\"position:absolute;width:1px;height:1px;opacity:0;"
              "pointer-events:none;border:0\" srcdoc=\"" +
              escape(script) + "\"></iframe>")));
}
} // namespace umr
