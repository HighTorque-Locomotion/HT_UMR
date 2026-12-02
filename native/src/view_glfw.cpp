#include "umr/view_glfw.hpp"
#include "umr/process.hpp"
#include "umr/smplx.hpp"
#include "umr/view_capture.hpp"
#include "umr/view_ui_panel.hpp"
#include "umr/view_ui_state.hpp"
#include <ctime>
#include <iomanip>
#include <sstream>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <thread>
namespace umr {
namespace {
double now() {
  return std::chrono::duration<double>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? double(v.boolean)
                                       : std::stod(v.text);
}
double get(const Value &v, const char *key, double fallback) {
  auto p = v.find(key);
  return p ? number(*p) : fallback;
}
bool flag(const Value &v, const char *key, bool fallback = false) {
  auto p = v.find(key);
  return p ? p->truth() : fallback;
}
bool has(const Cache &fields, const char *name) {
  for (auto &[key, a] : fields)
    if (key == name)
      return true;
  return false;
}
int64_t round_even(double x) { return std::nearbyint(x); }
struct Window {
  GLFWwindow *p = nullptr;
  Window(int width, int height) {
    if (!glfwInit())
      throw Error("RuntimeError",
                  "Could not initialize GLFW for --viewer-backend glfw-ui.");
    p = glfwCreateWindow(std::max(640, width), std::max(480, height),
                         "Retarget viewer", nullptr, nullptr);
    if (!p) {
      glfwTerminate();
      throw Error("RuntimeError",
                  "Could not create GLFW window for --viewer-backend glfw-ui.");
    }
    glfwMakeContextCurrent(p);
    glfwSwapInterval(1);
  }
  ~Window() {
    if (p)
      glfwDestroyWindow(p);
    glfwTerminate();
  }
};
struct Scene {
  mjvScene value;
  Scene(const mjModel *model, int capacity) {
    mjv_defaultScene(&value);
    mjv_makeScene(model, &value, capacity);
  }
  ~Scene() { mjv_freeScene(&value); }
};
struct Context {
  mjrContext value;
  Context(const mjModel *model) {
    mjr_defaultContext(&value);
    mjr_makeContext(model, &value, mjFONTSCALE_150);
  }
  ~Context() { mjr_freeContext(&value); }
};
std::filesystem::path capture_path(const std::filesystem::path &root,
                                   const char *prefix, const char *suffix) {
  auto directory = root / "visualizations/viewer_captures";
  std::filesystem::create_directories(directory);
  auto seconds = std::time(nullptr);
  std::tm local{};
  localtime_r(&seconds, &local);
  std::ostringstream name;
  name << prefix << '_' << std::put_time(&local, "%Y%m%d_%H%M%S") << '_'
       << std::setfill('0') << std::setw(3) << int(std::fmod(now(), 1.) * 1000)
       << suffix;
  return directory / name.str();
}
std::vector<std::byte> capture_frame(mjrContext &context, mjvScene &scene) {
  constexpr int width = 2560, height = 1440;
  std::vector<std::byte> rgb(size_t(width) * height * 3), flipped(rgb.size());
  mjrRect viewport{0, 0, width, height};
  mjr_setBuffer(mjFB_OFFSCREEN, &context);
  mjr_render(viewport, &scene, &context);
  mjr_readPixels(reinterpret_cast<unsigned char *>(rgb.data()), nullptr,
                 viewport, &context);
  mjr_setBuffer(mjFB_WINDOW, &context);
  for (int y = 0; y < height; ++y)
    std::memcpy(flipped.data() + size_t(y) * width * 3,
                rgb.data() + size_t(height - 1 - y) * width * 3,
                size_t(width) * 3);
  return flipped;
}
struct CaptureWorkers {
  std::unique_ptr<AsyncViewVideoWriter> active;
  std::vector<std::unique_ptr<AsyncViewVideoWriter>> finishing;
  std::vector<std::jthread> snapshots;
  ~CaptureWorkers() {
    if (active)
      active->close_async();
  }
};
std::array<double, 2> mouse_position(GLFWwindow *window) {
  double x, y;
  int w, h, fw, fh;
  glfwGetCursorPos(window, &x, &y);
  glfwGetWindowSize(window, &w, &h);
  glfwGetFramebufferSize(window, &fw, &fh);
  return {x * double(fw) / std::max(1, w), y * double(fh) / std::max(1, h)};
}
bool contains(const Value &rect, double x, double y) {
  double a = number(rect.items[0]), b = number(rect.items[1]),
         w = number(rect.items[2]), h = number(rect.items[3]);
  return a <= x && x <= a + w && b <= y && y <= b + h;
}
struct UI {
  Value state = Value::object(), controls = Value::object();
  Value options;
  const mjModel *model;
  mjvScene *scene;
  mjvCamera *camera;
  int64_t count;
  double fps, last_x = 0, last_y = 0;
  bool left = false, middle = false, right = false;
  std::exception_ptr error;
  bool panel(double x) {
    return get(state, "panel_x", 0) <= x &&
           x <= get(state, "panel_x", 0) + get(state, "panel_w", 0);
  }
  void key(int key, int action, int mods) {
    view_ui_key(state, key, action, mods, count, fps, now());
  }
  void button(GLFWwindow *window, int button, int action) {
    auto pos = mouse_position(window);
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
      if (action == GLFW_PRESS) {
        for (auto &[name, c] : controls.entries) {
          auto r = c.find("hit_rect");
          if (!r)
            r = c.find("rect");
          if (r && contains(*r, pos[0], pos[1])) {
            state.set("panel_active", Value::logical(true));
            view_ui_control(state, name, c, pos[0], count, fps, now());
            return;
          }
        }
        if (panel(pos[0])) {
          state.set("panel_active", Value::logical(true));
          return;
        }
        left = true;
      } else if (action == GLFW_RELEASE) {
        state.set("drag", {});
        state.set("panel_active", Value::logical(false));
        left = false;
      }
    } else if (button == GLFW_MOUSE_BUTTON_MIDDLE)
      middle = action == GLFW_PRESS;
    else if (button == GLFW_MOUSE_BUTTON_RIGHT)
      right = action == GLFW_PRESS;
    glfwGetCursorPos(window, &last_x, &last_y);
  }
  void cursor(GLFWwindow *window, double x, double y) {
    auto pos = mouse_position(window);
    auto drag = state.find("drag");
    if (drag && drag->kind != Value::Kind::Null) {
      auto c = controls.find(drag->text);
      if (c && (drag->text == "frame_slider" ||
                drag->text == "ghost_interval_slider"))
        view_ui_slider(state, drag->text == "ghost_interval_slider",
                       *c->find("rect"), pos[0], count);
      return;
    }
    if (flag(state, "panel_active") || panel(pos[0]) ||
        !(left || middle || right))
      return;
    int width, height;
    glfwGetWindowSize(window, &width, &height);
    double dx = x - last_x, dy = y - last_y;
    last_x = x;
    last_y = y;
    bool shift = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                 glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    auto action = right  ? (shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V)
                  : left ? (shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V)
                         : mjMOUSE_ZOOM;
    mjv_moveCamera(model, action, dx / std::max(1, height),
                   dy / std::max(1, height), scene, camera);
  }
  void scroll(GLFWwindow *window, double y) {
    if (panel(mouse_position(window)[0]))
      return;
    mjv_moveCamera(model, mjMOUSE_ZOOM, 0, -.05 * y, scene, camera);
  }
  template <class F> static void callback(GLFWwindow *window, F fn) noexcept {
    auto self = static_cast<UI *>(glfwGetWindowUserPointer(window));
    try {
      fn(*self);
    } catch (...) {
      self->error = std::current_exception();
      glfwSetWindowShouldClose(window, 1);
    }
  }
};
mjrRect viewport(const Value &r, int height) {
  double x = number(r.items[0]), y = number(r.items[1]), w = number(r.items[2]),
         h = number(r.items[3]);
  return {int(round_even(x)), int(round_even(double(height) - y - h)),
          std::max(1, int(round_even(w))), std::max(1, int(round_even(h)))};
}
void paint_panel(const ViewPanel &panel, int height, mjrContext *context) {
  for (auto &c : panel.commands.items) {
    auto rect = viewport(*c.find("rect"), height);
    auto &color = c.find("rgba")->items;
    float rgba[4];
    for (int j = 0; j < 4; ++j)
      rgba[j] = number(color[j]);
    if (c.find("kind")->text == "rect")
      mjr_rectangle(rect, rgba[0], rgba[1], rgba[2], rgba[3]);
    else {
      auto &rgb = c.find("rgb")->items;
      mjr_label(rect, mjFONT_NORMAL, c.find("text")->text.c_str(), rgba[0],
                rgba[1], rgba[2], rgba[3], number(rgb[0]), number(rgb[1]),
                number(rgb[2]), context);
    }
  }
}
void ghost_trail(mjvScene &scene, const mjModel *model, mjData *data,
                 mjvScene &ghost_scene, const mjvOption &option,
                 const mjvPerturb &perturb, mjvCamera &camera,
                 const at::Tensor &q, const Value &ghosts) {
  for (size_t i = 0; i < ghosts.items.size(); ++i) {
    int64_t frame = number(*ghosts.items[i].find("frame"));
    std::copy_n(q.data_ptr<double>() + frame * q.size(1), q.size(1),
                data->qpos);
    mj_forward(model, data);
    mjv_updateScene(model, data, &option, &perturb, &camera, mjCAT_ALL,
                    &ghost_scene);
    double ratio = ghosts.items.size() <= 1
                       ? 1.
                       : double(i) / (ghosts.items.size() - 1),
           alpha = std::clamp(.2 + .7 * ratio, 0., 1.);
    for (int j = 0; j < ghost_scene.ngeom; ++j) {
      if (scene.ngeom >= scene.maxgeom)
        return;
      auto &source = ghost_scene.geoms[j];
      if (source.type == mjGEOM_PLANE)
        continue;
      auto &dest = scene.geoms[scene.ngeom++];
      dest = source;
      dest.category = mjCAT_DECOR;
      dest.rgba[3] = std::min(double(dest.rgba[3]), alpha);
      dest.transparent = 1;
      dest.label[0] = 0;
    }
  }
}
} // namespace
void run_glfw_viewer(const std::filesystem::path &xml, const Array &input,
                     const Value &options, const Cache &overlays, double fps,
                     const std::filesystem::path &root) {
  (void)root;
  char error[2048]{};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  configure_view_model(model.get(), options);
  auto q = array_tensor(input).to(at::kDouble).contiguous();
  if (q.dim() != 2 || q.size(1) != model->nq || q.size(0) == 0 || q.size(1) < 3)
    throw Error("ValueError", "Invalid viewer qpos shape");
  Window window(get(options, "ui_window_width", 2400),
                get(options, "ui_window_height", 1500));
  model->vis.global.offwidth = std::max(model->vis.global.offwidth, 2560);
  model->vis.global.offheight = std::max(model->vis.global.offheight, 1440);
  size_t needed = 128;
  for (auto &[k, a] : overlays) {
    if (k == "source.slot_ids" || k == "robot.slot_ids")
      needed += a.shape[0];
    if (k == "ground.capacity")
      needed += array_tensor(a).item<int64_t>();
  }
  size_t capacity = model->ngeom * (size_t(q.size(0)) + 1) + needed + 512;
  if (capacity > INT32_MAX)
    throw Error("OverflowError", "viewer scene capacity exceeds int32");
  Scene scene(model.get(), std::max<size_t>(capacity, 2048)),
      ghost_scene(model.get(), std::max(model->ngeom + 512, 2048));
  Context context(model.get());
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(
      mj_makeData(model.get()), mj_deleteData),
      ghost_data(mj_makeData(model.get()), mj_deleteData);
  mjvOption option;
  mjv_defaultOption(&option);
  mjvPerturb perturb;
  mjv_defaultPerturb(&perturb);
  mjvCamera camera;
  mjv_defaultCamera(&camera);
  camera.type = mjCAMERA_FREE;
  auto initial = prepare_view_camera(input, options);
  auto look = array_tensor(initial[0].second);
  std::array<double, 3> fixed;
  std::copy_n(look.data_ptr<double>(), 3, fixed.begin());
  double distance = array_tensor(initial[1].second).item<double>();
  std::copy(fixed.begin(), fixed.end(), camera.lookat);
  camera.distance = distance;
  camera.azimuth = get(options, "camera_azimuth", -135.);
  camera.elevation = get(options, "camera_elevation", -18.);
  ViewCameraState camera_state;
  UI ui;
  ui.options = options;
  ui.model = model.get();
  ui.scene = &scene.value;
  ui.camera = &camera;
  ui.count = q.size(0);
  ui.fps = fps;
  auto set = [&](const char *key, Value value) { ui.state.set(key, value); };
  set("paused", Value::logical(flag(options, "paused", true)));
  set("frame_cursor", Value::integer("0"));
  set("speed", Value::floating(1.));
  set("speed_min", Value::floating(.1));
  set("speed_max", Value::floating(4.));
  set("show_source_slots", Value::logical(flag(options, "show_source_slots") &&
                                          has(overlays, "source.points")));
  set("show_robot_slots",
      Value::logical(flag(options, "show_robot_slots", true) &&
                     has(overlays, "robot.geom_ids")));
  set("show_ground_contact_map",
      Value::logical(flag(options, "show_ground_contact_map", true) &&
                     has(overlays, "ground.distances")));
  set("drag", {});
  set("panel_active", Value::logical(false));
  set("manual_seek", Value::logical(false));
  set("panel_x", Value::floating(0));
  set("panel_w", Value::floating(get(options, "ui_panel_width", 320)));
  set("pulse", Value::object());
  set("lock_camera", Value::logical(flag(options, "lock_camera", true)));
  set("ghost_enabled", Value::logical(flag(options, "ghost_trail")));
  set("ghost_interval_seconds",
      Value::floating(std::clamp(get(options, "ghost_interval", 1), 0., 5.)));
  set("ghosts", Value::array());
  set("ghost_frame_set", Value::array());
  set("last_ghost_sample_frame", {});
  set("snapshot_requested", Value::logical(false));
  set("record_toggle_requested", Value::logical(false));
  set("recording", Value::logical(false));
  set("record_writer", {});
  set("record_path", {});
  set("record_frame_count", Value::integer("0"));
  glfwSetWindowUserPointer(window.p, &ui);
  glfwSetKeyCallback(
      window.p, [](GLFWwindow *w, int key, int, int action, int mods) {
        UI::callback(w, [&](UI &u) { u.key(key, action, mods); });
      });
  glfwSetMouseButtonCallback(window.p, [](GLFWwindow *w, int b, int a, int) {
    UI::callback(w, [&](UI &u) { u.button(w, b, a); });
  });
  glfwSetCursorPosCallback(window.p, [](GLFWwindow *w, double x, double y) {
    UI::callback(w, [&](UI &u) { u.cursor(w, x, y); });
  });
  glfwSetScrollCallback(window.p, [](GLFWwindow *w, double, double y) {
    UI::callback(w, [&](UI &u) { u.scroll(w, y); });
  });
  auto timing = Value::object();
  timing.set("last_frame_time", Value::floating(now()));
  timing.set("hold_last", Value::floating(now()));
  timing.set("hold_accum", Value::floating(0));
  timing.set("playback_accum", Value::floating(0));
  int64_t iterations = 0, limit = 0;
  if (auto s = std::getenv("UMR_VIEW_UI_TEST_FRAMES"))
    limit = std::stoll(s);
  CaptureWorkers captures;
  auto stop_recording = [&] {
    if (!captures.active) {
      set("recording", Value::logical(false));
      return;
    }
    captures.active->close_async();
    captures.finishing.push_back(std::move(captures.active));
    set("record_writer", {});
    set("recording", Value::logical(false));
    set("record_path", {});
    set("record_frame_count", Value::integer("0"));
  };
  auto pulse = [&](const char *name) {
    ui.state.find("pulse")->set(name, Value::floating(now()));
  };
  Value test_events = Value::array();
  if (auto path = std::getenv("UMR_VIEW_UI_TEST_EVENTS")) {
    std::ifstream in(path);
    test_events =
        parse_json(std::string{std::istreambuf_iterator<char>(in), {}});
  }
  while (!glfwWindowShouldClose(window.p)) {
    int64_t cursor =
        view_ui_begin_tick(ui.state, timing, options, q.size(0), fps, now(),
                           glfwGetKey(window.p, GLFW_KEY_Q) == GLFW_PRESS,
                           glfwGetKey(window.p, GLFW_KEY_E) == GLFW_PRESS);
    std::copy_n(q.data_ptr<double>() + cursor * q.size(1), q.size(1),
                data->qpos);
    mj_forward(model.get(), data.get());
    std::copy_n(camera.lookat, 3, camera_state.lookat.begin());
    camera_state.distance = camera.distance;
    camera_state.azimuth = camera.azimuth;
    camera_state.elevation = camera.elevation;
    auto camera_options = options;
    camera_options.set("lock_camera", *ui.state.find("lock_camera"));
    std::array<double, 3> center;
    std::copy_n(data->qpos, 3, center.begin());
    update_view_camera(camera_state, camera_options, center, fixed, distance,
                       cursor, true, flag(ui.state, "lock_camera", true));
    std::copy(camera_state.lookat.begin(), camera_state.lookat.end(),
              camera.lookat);
    camera.distance = camera_state.distance;
    camera.azimuth = camera_state.azimuth;
    camera.elevation = camera_state.elevation;
    int width, height;
    glfwGetFramebufferSize(window.p, &width, &height);
    int panel = std::max(240, std::min(int(get(options, "ui_panel_width", 320)),
                                       std::max(240, width / 2)));
    mjrRect viewport{panel, 0, std::max(1, width - panel), height};
    mjv_updateScene(model.get(), data.get(), &option, &perturb, &camera,
                    mjCAT_ALL, &scene.value);
    view_ui_ghost_sample(ui.state, cursor, fps, {});
    ghost_trail(scene.value, model.get(), ghost_data.get(), ghost_scene.value,
                option, perturb, camera, q, *ui.state.find("ghosts"));
    Cache shown;
    for (auto &[key, a] : overlays)
      if ((key.starts_with("source.") && flag(ui.state, "show_source_slots")) ||
          (key.starts_with("robot.") && flag(ui.state, "show_robot_slots")) ||
          (key.starts_with("ground.") &&
           flag(ui.state, "show_ground_contact_map")))
        shown.emplace_back(key, a);
    draw_view_overlays(scene.value, model.get(), data.get(), shown, cursor);
    for (auto &event : test_events.items)
      if (get(event, "iteration", -1) == iterations)
        set(event.find("key")->text.c_str(), *event.find("value"));
    bool record_requested = flag(ui.state, "record_toggle_requested"),
         snapshot_requested = flag(ui.state, "snapshot_requested");
    ui.state.entries.erase(
        std::remove_if(ui.state.entries.begin(), ui.state.entries.end(),
                       [](const auto &item) {
                         return item.first == "record_toggle_requested" ||
                                item.first == "snapshot_requested";
                       }),
        ui.state.entries.end());
    if (record_requested) {
      pulse("record");
      if (flag(ui.state, "recording"))
        stop_recording();
      else
        try {
          auto path = capture_path(root, "recording", ".mp4");
          double video_fps = get(options, "record_fps", 0);
          if (!(video_fps > 0))
            video_fps = 60.;
          captures.active = std::make_unique<AsyncViewVideoWriter>(
              native_ffmpeg(), path, 2560, 1440, std::max(video_fps, 1e-6));
          set("record_writer", Value::logical(true));
          set("recording", Value::logical(true));
          set("record_path", Value::string(path.string()));
          set("record_frame_count", Value::integer("0"));
        } catch (const std::exception &e) {
          set("record_writer", {});
          set("recording", Value::logical(false));
          std::cerr << "[RetargetVis][WARN] recording failed to start: "
                    << e.what() << '\n';
        }
    }
    if (snapshot_requested) {
      try {
        auto path = capture_path(root, "snapshot", ".png");
        auto pixels = capture_frame(context.value, scene.value);
        captures.snapshots.emplace_back([path, pixels = std::move(pixels)] {
          try {
            write_view_png(path, pixels, 2560, 1440);
          } catch (const std::exception &e) {
            std::cerr << "[RetargetVis][WARN] snapshot write failed: "
                      << e.what() << '\n';
          }
        });
      } catch (const std::exception &e) {
        std::cerr << "[RetargetVis][WARN] snapshot failed: " << e.what()
                  << '\n';
      }
      pulse("snapshot");
    }
    if (flag(ui.state, "recording") && captures.active) {
      try {
        if (captures.active->can_accept()) {
          if (captures.active->submit(
                  capture_frame(context.value, scene.value)))
            set("record_frame_count",
                Value::integer(std::to_string(
                    int64_t(get(ui.state, "record_frame_count", 0)) + 1)));
        } else
          captures.active->drop_frame();
      } catch (const std::exception &e) {
        std::cerr << "[RetargetVis][WARN] recording frame failed: " << e.what()
                  << '\n';
        stop_recording();
      }
    }
    mjr_render(viewport, &scene.value, &context.value);
    auto panel_commands = make_view_ui_panel(
        ui.state, width, height, get(options, "ui_panel_width", 320), q.size(0),
        has(overlays, "source.points"), now());
    paint_panel(panel_commands, height, &context.value);
    ui.controls = std::move(panel_commands.controls);
    if (iterations == 0)
      if (const char *path = std::getenv("UMR_VIEW_UI_FRAME_NPY")) {
        std::vector<std::byte> rgb(size_t(width) * height * 3),
            flipped(rgb.size());
        mjrRect full{0, 0, width, height};
        mjr_readPixels(reinterpret_cast<unsigned char *>(rgb.data()), nullptr,
                       full, &context.value);
        for (int y = 0; y < height; ++y)
          std::memcpy(flipped.data() + size_t(y) * width * 3,
                      rgb.data() + size_t(height - 1 - y) * width * 3,
                      size_t(width) * 3);
        write_npy(path, make_array("|u1", {size_t(height), size_t(width), 3},
                                   false, std::move(flipped)));
      }
    glfwSwapBuffers(window.p);
    glfwPollEvents();
    if (ui.error)
      std::rethrow_exception(ui.error);
    ++iterations;
    if (limit && iterations >= limit)
      break;
    if (flag(ui.state, "paused", true)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      continue;
    }
    if (!flag(options, "rate_limit", true))
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    view_ui_end_tick(ui.state, options, q.size(0));
  }
  stop_recording();
  if (auto path = std::getenv("UMR_VIEW_UI_AUDIT")) {
    std::ofstream out(path);
    auto result = Value::object();
    result.set("ui", ui.state);
    result.set("timing", timing);
    result.set("iterations", Value::integer(std::to_string(iterations)));
    out << result.json();
  }
}
} // namespace umr
