#include "umr/view_passive.hpp"
#include "glfw_adapter.h"
#include "simulate.h"
#include "umr/smplx.hpp"
#include <chrono>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <thread>
namespace umr {
namespace {
double now() {
  return std::chrono::duration<double>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}
double number(const Value &v, const char *k, double fallback = 0) {
  auto p = v.find(k);
  return !p                              ? fallback
         : p->kind == Value::Kind::Float ? p->real
                                         : std::stod(p->text);
}
bool flag(const Value &v, const char *k, bool fallback = false) {
  auto p = v.find(k);
  return p ? p->truth() : fallback;
}
struct KeyPoller {
  void *lib = nullptr, *display = nullptr;
  int (*close)(void *) = nullptr;
  int (*query)(void *, char *) = nullptr;
  std::array<std::array<unsigned int, 2>, 2> codes{};
  KeyPoller() {
#ifdef __linux__
    if (!std::getenv("DISPLAY"))
      return;
    lib = dlopen("libX11.so.6", RTLD_LAZY | RTLD_LOCAL);
    if (!lib)
      return;
    auto open =
        reinterpret_cast<void *(*)(const char *)>(dlsym(lib, "XOpenDisplay"));
    close = reinterpret_cast<int (*)(void *)>(dlsym(lib, "XCloseDisplay"));
    query =
        reinterpret_cast<int (*)(void *, char *)>(dlsym(lib, "XQueryKeymap"));
    auto code = reinterpret_cast<unsigned char (*)(void *, unsigned long)>(
        dlsym(lib, "XKeysymToKeycode"));
    if (!open || !close || !query || !code)
      return;
    display = open(nullptr);
    if (!display)
      return;
    codes = {{{code(display, 'q'), code(display, 'Q')},
              {code(display, 'e'), code(display, 'E')}}};
#endif
  }
  ~KeyPoller() {
    if (display && close)
      close(display);
    if (lib)
      dlclose(lib);
  }
  bool pressed(int which) {
    if (!display)
      return false;
    char map[32]{};
    if (!query(display, map))
      return false;
    for (auto c : codes[which])
      if (c > 0 && (static_cast<unsigned char>(map[c >> 3]) & (1 << (c & 7))))
        return true;
    return false;
  }
};
struct Adapter : mujoco::GlfwAdapter {
  std::function<void(int)> callback;
  void OnKey(int k, int scan, int action) override {
    mujoco::GlfwAdapter::OnKey(k, scan, action);
    if (IsKeyDownEvent(action) && callback)
      callback(last_key_);
  }
};
struct Scene {
  mjvScene value;
  Scene(mjModel *m) {
    mjv_defaultScene(&value);
    mjv_makeScene(m, &value, mujoco::Simulate::kMaxGeom);
  }
  ~Scene() { mjv_freeScene(&value); }
};
} // namespace
void run_passive_viewer(const std::filesystem::path &xml, const Array &input,
                        const Value &options, const Cache &overlays, double fps,
                        bool all_mode, double all_distance) {
  char error[4096]{};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  configure_view_model(model.get(), options);
  auto q = array_tensor(input).to(at::kDouble).contiguous();
  if (q.dim() != 2 || q.size(0) == 0 || q.size(1) != model->nq || q.size(1) < 3)
    throw Error("ValueError", "Invalid passive viewer qpos");
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(
      mj_makeData(model.get()), mj_deleteData);
  std::copy_n(q.data_ptr<double>(), q.size(1), data->qpos);
  mj_forward(model.get(), data.get());
  mjvCamera camera;
  mjv_defaultCamera(&camera);
  mjvOption option;
  mjv_defaultOption(&option);
  mjvPerturb perturb;
  mjv_defaultPerturb(&perturb);
  KeyPoller poller;
  double hold_last = now(), accum = 0;
  Scene scene(model.get());
  auto adapter = std::make_unique<Adapter>();
  auto *keys = adapter.get();
  auto owner = std::make_unique<mujoco::Simulate>(std::move(adapter), &camera,
                                                  &option, &perturb, true);
  auto &sim = *owner;
  sim.user_scn = &scene.value;
  sim.ui0_enable = flag(options, "show_left_ui");
  sim.ui1_enable = flag(options, "show_right_ui");
  auto fixed_fields = prepare_view_camera(input, options);
  auto look = array_tensor(fixed_fields[0].second);
  std::array<double, 3> fixed;
  std::copy_n(look.data_ptr<double>(), 3, fixed.begin());
  double distance = array_tensor(fixed_fields[1].second).item<double>();
  if (all_mode) {
    fixed = {0, 0, .7};
    distance = all_distance;
  }
  bool paused = flag(options, "paused", true),
       locked = flag(options, "lock_camera", true);
  int64_t cursor = 0, iterations = 0, limit = 0;
  int64_t second = std::max<int64_t>(1, std::nearbyint(fps));
  auto key = [&](int k) {
    std::lock_guard lock(sim.mtx);
    if (k == ' ')
      paused = !paused;
    else if ((k == 'F' || k == 'f') && !all_mode)
      locked = !locked;
    else if (k == 'R' || k == 'r')
      cursor = 0;
    else if (k == 'A' || k == 'a')
      cursor = std::max<int64_t>(0, cursor - 1);
    else if (k == 'D' || k == 'd')
      cursor = std::min<int64_t>(q.size(0) - 1, cursor + 1);
    else if (k == 'Q' || k == 'q')
      cursor = std::max<int64_t>(0, cursor - second);
    else if (k == 'E' || k == 'e')
      cursor = std::min<int64_t>(q.size(0) - 1, cursor + second);
  };
  keys->callback = key;
  Value events = Value::array();
  if (auto path = std::getenv("UMR_VIEW_PASSIVE_EVENTS")) {
    std::ifstream in(path);
    events = parse_json(std::string{std::istreambuf_iterator<char>(in), {}});
  }
  if (auto s = std::getenv("UMR_VIEW_PASSIVE_TEST_FRAMES"))
    limit = std::stoll(s);
  auto audit = Value::array();
  std::exception_ptr failure;
  std::jthread worker([&] {
    try {
      sim.LoadMessage("");
      sim.Load(model.get(), data.get(), "");
      ViewCameraState state;
      state.distance = distance;
      state.azimuth = number(options, "camera_azimuth", -135);
      state.elevation = number(options, "camera_elevation", -18);
      // Passive root mode with unlocked camera retains MuJoCo's default lookat.
      std::copy_n(camera.lookat, 3, state.lookat.begin());
      if (all_mode)
        state.lookat = fixed;
      auto apply_camera = [&] {
        if (all_mode) {
          if (flag(options, "follow_root", true))
            std::copy(fixed.begin(), fixed.end(), camera.lookat);
          return;
        }
        std::copy_n(camera.lookat, 3, state.lookat.begin());
        state.distance = camera.distance;
        state.azimuth = camera.azimuth;
        state.elevation = camera.elevation;
        std::array<double, 3> center;
        std::copy_n(data->qpos, 3, center.begin());
        auto opts = options;
        opts.set("lock_camera", Value::logical(locked));
        update_view_camera(state, opts, center, fixed, distance, cursor, true,
                           locked);
        std::copy(state.lookat.begin(), state.lookat.end(), camera.lookat);
        camera.distance = state.distance;
        camera.azimuth = state.azimuth;
        camera.elevation = state.elevation;
      };
      camera.distance = distance;
      camera.azimuth = state.azimuth;
      camera.elevation = state.elevation;
      if (all_mode)
        std::copy(fixed.begin(), fixed.end(), camera.lookat);
      else
        apply_camera();
      double last = now(),
             speed = std::max(number(options, "seek_hold_speed", 4), 0.);
      double dt = 1. / std::max(fps, 1e-6);
      while (!sim.exitrequest.load()) {
        bool manual = false;
        {
          std::lock_guard lock(sim.mtx);
          for (auto &e : events.items)
            if (number(e, "iteration", -1) == iterations)
              key(int(number(e, "key")));
          double clock = now();
          int direction = 0;
          if (poller.display && speed > 0) {
            direction = -int(poller.pressed(0));
            direction += int(poller.pressed(1));
            if (direction) {
              accum += direction * std::max(fps, 1e-6) * speed *
                       std::clamp(clock - hold_last, 0., .25);
              auto steps = int64_t(accum);
              manual = true;
              if (steps) {
                accum -= steps;
                cursor = std::clamp<int64_t>(cursor + steps, 0, q.size(0) - 1);
              }
            } else
              accum = 0;
          }
          hold_last = clock;
          std::copy_n(q.data_ptr<double>() + cursor * q.size(1), q.size(1),
                      data->qpos);
          mj_forward(model.get(), data.get());
          scene.value.ngeom = 0;
          draw_view_overlays(scene.value, model.get(), data.get(), overlays,
                             cursor);
          apply_camera();
          sim.Sync();
          if (std::getenv("UMR_VIEW_PASSIVE_AUDIT")) {
            Value row = Value::object();
            row.set("frame", Value::integer(std::to_string(cursor)));
            row.set("paused", Value::logical(paused));
            row.set("locked", Value::logical(locked));
            auto values = Value::array();
            for (auto x : camera.lookat)
              values.items.push_back(Value::floating(x));
            for (auto x : {camera.distance, camera.azimuth, camera.elevation})
              values.items.push_back(Value::floating(x));
            row.set("camera", values);
            audit.items.push_back(row);
          }
        }
        ++iterations;
        if (limit && iterations >= limit)
          break;
        if (manual) {
          last = now();
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        bool is_paused;
        {
          std::lock_guard lock(sim.mtx);
          is_paused = paused;
        }
        if (is_paused) {
          last = now();
          std::this_thread::sleep_for(std::chrono::milliseconds(30));
          continue;
        }
        if (flag(options, "rate_limit", true)) {
          double elapsed = now() - last;
          if (elapsed < dt)
            std::this_thread::sleep_for(
                std::chrono::duration<double>(dt - elapsed));
          last = now();
        } else
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        {
          std::lock_guard lock(sim.mtx);
          ++cursor;
          if (cursor >= q.size(0)) {
            if (flag(options, "loop", true))
              cursor = 0;
            else {
              cursor = q.size(0) - 1;
              paused = true;
            }
          }
        }
      }
    } catch (...) {
      failure = std::current_exception();
    }
    sim.exitrequest.store(1);
  });
  sim.RenderLoop();
  worker.join();
  if (failure)
    std::rethrow_exception(failure);
  if (auto path = std::getenv("UMR_VIEW_PASSIVE_AUDIT")) {
    std::ofstream out(path);
    out << audit.json();
  }
}
} // namespace umr
