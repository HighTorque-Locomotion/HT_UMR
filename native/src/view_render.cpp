#include "umr/view_render.hpp"
#include "umr/numerics.hpp"
#include "umr/smplx.hpp"
#include "umr/sort.hpp"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mujoco/mujoco.h>
#include <set>
namespace umr {
namespace {
struct EglContext {
  EGLDisplay display = EGL_NO_DISPLAY;
  EGLContext context = EGL_NO_CONTEXT;
  EglContext() {
    try {
      initialize();
    } catch (...) {
      release();
      throw;
    }
  }
  void initialize() {
    eglReleaseThread();
    auto query = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(
        eglGetProcAddress("eglQueryDevicesEXT"));
    auto get = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
        eglGetProcAddress("eglGetPlatformDisplayEXT"));
    if (!query || !get)
      throw Error("RuntimeError", "EGL platform device extension unavailable");
    EGLint count = 0;
    if (!query(0, nullptr, &count))
      throw Error("RuntimeError", "Cannot enumerate EGL devices");
    std::vector<EGLDeviceEXT> devices(count);
    if (!query(count, devices.data(), &count))
      throw Error("RuntimeError", "Cannot enumerate EGL devices");
    int first = 0, last = count;
    if (auto value = std::getenv("MUJOCO_EGL_DEVICE_ID")) {
      first = std::stoi(value);
      last = first + 1;
      if (first < 0 || first >= count)
        throw Error("RuntimeError", "MUJOCO_EGL_DEVICE_ID out of range");
    }
    for (int i = first; i < last; ++i) {
      auto d = get(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
      if (d != EGL_NO_DISPLAY && eglGetError() == EGL_SUCCESS &&
          eglInitialize(d, nullptr, nullptr) && eglGetError() == EGL_SUCCESS) {
        display = d;
        break;
      }
    }
    if (display == EGL_NO_DISPLAY)
      throw Error("RuntimeError", "Cannot initialize EGL device display");
    const EGLint attributes[] = {EGL_RED_SIZE,
                                 8,
                                 EGL_GREEN_SIZE,
                                 8,
                                 EGL_BLUE_SIZE,
                                 8,
                                 EGL_ALPHA_SIZE,
                                 8,
                                 EGL_DEPTH_SIZE,
                                 24,
                                 EGL_STENCIL_SIZE,
                                 8,
                                 EGL_COLOR_BUFFER_TYPE,
                                 EGL_RGB_BUFFER,
                                 EGL_SURFACE_TYPE,
                                 EGL_PBUFFER_BIT,
                                 EGL_RENDERABLE_TYPE,
                                 EGL_OPENGL_BIT,
                                 EGL_NONE};
    EGLConfig config{};
    EGLint configs = 0;
    if (!eglChooseConfig(display, attributes, &config, 1, &configs) ||
        configs < 1)
      throw Error("RuntimeError", "EGL framebuffer configuration unavailable");
    eglBindAPI(EGL_OPENGL_API);
    context = eglCreateContext(display, config, EGL_NO_CONTEXT, nullptr);
    if (context == EGL_NO_CONTEXT ||
        !eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context))
      throw Error("RuntimeError", "Cannot create current EGL context");
  }
  ~EglContext() { release(); }
  void release() noexcept {
    if (context != EGL_NO_CONTEXT) {
      if (eglGetCurrentContext() == context)
        eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
      eglDestroyContext(display, context);
      eglReleaseThread();
      context = EGL_NO_CONTEXT;
    }
    if (display != EGL_NO_DISPLAY) {
      eglTerminate(display);
      display = EGL_NO_DISPLAY;
    }
  }
};
using Tensors = std::map<std::string, at::Tensor>;
double number(const Value &v, const char *k, double fallback) {
  auto p = v.find(k);
  if (!p)
    return fallback;
  if (p->kind == Value::Kind::Float)
    return p->real;
  if (p->kind == Value::Kind::Bool)
    return p->boolean;
  return std::stod(p->text);
}
bool flag(const Value &v, const char *k, bool fallback) {
  auto p = v.find(k);
  return p ? p->truth() : fallback;
}
double scalar(const Tensors &t, const char *k) {
  return t.at(k).item<double>();
}
std::vector<double> world_points(const mjData *d, const at::Tensor &geom,
                                 const at::Tensor &positions,
                                 const at::Tensor &ids) {
  auto g = geom.to(at::kInt).contiguous(),
       p = positions.to(at::kDouble).contiguous(),
       select = ids.to(at::kInt).contiguous();
  std::vector<double> out(select.numel() * 3);
  std::map<int, std::vector<size_t>> groups;
  for (int64_t i = 0; i < select.numel(); ++i) {
    int index = select.data_ptr<int>()[i];
    if (index < 0 || index >= g.numel() || index >= p.size(0))
      throw Error("IndexError", "Viewer slot binding index out of range");
    groups[g.data_ptr<int>()[index]].push_back(i);
  }
  for (auto &[id, rows] : groups) {
    if (id < 0)
      throw Error("IndexError", "Viewer geom id out of range");
    std::vector<double> local;
    for (auto row : rows) {
      int index = select.data_ptr<int>()[row];
      local.insert(local.end(), p.data_ptr<double>() + index * 3,
                   p.data_ptr<double>() + index * 3 + 3);
    }
    auto rotated = matmul({local.data(), rows.size(), 3, 3, 1},
                          {d->geom_xmat + id * 9, 3, 3, 1, 3});
    for (size_t i = 0; i < rows.size(); ++i)
      for (int j = 0; j < 3; ++j)
        out[rows[i] * 3 + j] = rotated[i * 3 + j] + d->geom_xpos[id * 3 + j];
  }
  return out;
}
template <class T>
Array audit_array(const std::vector<T> &v, size_t rows, size_t cols,
                  const char *dtype) {
  std::vector<std::byte> bytes(v.size() * sizeof(T));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return make_array(dtype, {rows, cols}, false, std::move(bytes));
}
void audit_scene(const mjvScene &scene, int64_t frame) {
  auto path = std::getenv("UMR_VIEW_SCENE_AUDIT");
  if (!path)
    return;
  std::vector<float> gf, cf, lf;
  std::vector<int64_t> gi, ci, li;
  for (int i = 0; i < scene.ngeom; ++i) {
    auto &g = scene.geoms[i];
    for (auto values : {std::span(g.size), std::span(g.pos)})
      gf.insert(gf.end(), values.begin(), values.end());
    gf.insert(gf.end(), g.mat, g.mat + 9);
    gf.insert(gf.end(), g.rgba, g.rgba + 4);
    gf.insert(gf.end(), {g.emission, g.specular, g.shininess, g.reflectance});
    gi.insert(gi.end(), {g.type, g.dataid, g.objtype, g.objid, g.category,
                         g.matid, g.texcoord, g.segid});
  }
  for (auto &c : scene.camera) {
    cf.insert(cf.end(), c.pos, c.pos + 3);
    cf.insert(cf.end(), c.forward, c.forward + 3);
    cf.insert(cf.end(), c.up, c.up + 3);
    cf.insert(cf.end(), {c.frustum_center, c.frustum_width, c.frustum_bottom,
                         c.frustum_top, c.frustum_near, c.frustum_far});
    ci.push_back(c.orthographic);
  }
  for (int i = 0; i < scene.nlight; ++i) {
    auto &l = scene.lights[i];
    lf.insert(lf.end(), l.pos, l.pos + 3);
    lf.insert(lf.end(), l.dir, l.dir + 3);
    lf.insert(lf.end(), l.attenuation, l.attenuation + 3);
    lf.insert(lf.end(), {l.cutoff, l.exponent});
    lf.insert(lf.end(), l.ambient, l.ambient + 3);
    lf.insert(lf.end(), l.diffuse, l.diffuse + 3);
    lf.insert(lf.end(), l.specular, l.specular + 3);
    lf.insert(lf.end(), {l.bulbradius, l.intensity, l.range});
    li.insert(li.end(), {l.id, l.type, l.texid, l.headlight, l.castshadow});
  }
  std::filesystem::create_directories(path);
  save_cache(std::filesystem::path(path) / (std::to_string(frame) + ".npz"),
             {{"geom_float", audit_array(gf, scene.ngeom, 23, "<f4")},
              {"geom_int", audit_array(gi, scene.ngeom, 8, "<i8")},
              {"camera_float", audit_array(cf, 2, 15, "<f4")},
              {"camera_int", audit_array(ci, 2, 1, "<i8")},
              {"light_float", audit_array(lf, scene.nlight, 23, "<f4")},
              {"light_int", audit_array(li, scene.nlight, 5, "<i8")}});
}
bool sphere(mjvScene &scene, const double *point, double radius,
            const float *color) {
  if (scene.ngeom >= scene.maxgeom)
    return false;
  double size[] = {radius, radius, radius},
         identity[] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
  auto &g = scene.geoms[scene.ngeom];
  mjv_initGeom(&g, mjGEOM_SPHERE, size, point, identity, color);
  g.category = mjCAT_DECOR;
  ++scene.ngeom;
  return true;
}
void draw(mjvScene &scene, const mjModel *m, const mjData *d, const Tensors &o,
          int64_t frame) {
  auto bind = [&](const char *geom, const char *local, const at::Tensor &ids) {
    auto g = o.at(geom).to(at::kInt).contiguous().clone();
    auto local_points = o.at(local),
         selected_ids = ids.to(at::kInt).contiguous();
    if (local_points.dim() != 2 || local_points.size(1) != 3)
      throw Error("ValueError", "Viewer local points must have shape (N, 3)");
    for (int64_t i = 0; i < selected_ids.numel(); ++i) {
      int index = selected_ids.data_ptr<int>()[i];
      if (index < 0 || index >= g.numel())
        throw Error("IndexError", "Viewer slot index out of range");
      int id = g.data_ptr<int>()[index];
      if (id < 0)
        id += m->ngeom;
      if (id < 0 || id >= m->ngeom)
        throw Error("IndexError", "Viewer geom id out of range");
      g.data_ptr<int>()[index] = id;
    }
    return world_points(d, g, local_points, ids);
  };
  if (o.contains("robot.slot_ids")) {
    auto points =
        bind("robot.geom_ids", "robot.local_pos", o.at("robot.slot_ids"));
    auto color = o.at("robot.colors").contiguous();
    for (size_t i = 0; i < points.size() / 3; ++i)
      if (!sphere(scene, points.data() + i * 3, scalar(o, "robot.radius"),
                  color.data_ptr<float>() + i * 4))
        break;
  }
  if (o.contains("ground.distances")) {
    auto distances = o.at("ground.distances")[frame].contiguous(),
         rank = o.at("ground.rank_distances")[frame].contiguous();
    float threshold = scalar(o, "ground.threshold");
    std::vector<int> active;
    for (int64_t i = 0; i < distances.numel(); ++i)
      if (distances.data_ptr<float>()[i] <= threshold)
        active.push_back(i);
    int64_t max = scalar(o, "ground.max_points");
    if (max > 0 && active.size() > size_t(max)) {
      std::vector<double> values;
      for (auto i : active)
        values.push_back(rank.data_ptr<float>()[i]);
      auto order = argsort(values);
      std::vector<int> chosen;
      for (int64_t i = 0; i < max; ++i)
        chosen.push_back(active[order[i]]);
      active = std::move(chosen);
    }
    if (!active.empty()) {
      auto ids =
          at::from_blob(active.data(), {int64_t(active.size())}, at::kInt)
              .clone();
      auto points = bind("ground.geom_ids", "ground.local_pos", ids);
      auto colors = view_ground_colors(distances.index({ids.to(at::kLong)}),
                                       scalar(o, "ground.threshold"),
                                       scalar(o, "ground.alpha"))
                        .contiguous();
      for (size_t i = 0; i < active.size(); ++i)
        if (!sphere(scene, points.data() + i * 3, scalar(o, "ground.radius"),
                    colors.data_ptr<float>() + i * 4))
          break;
    }
  }
  if (o.contains("source.slot_ids")) {
    auto ids = o.at("source.slot_ids").contiguous(),
         points = o.at("source.points")[frame].to(at::kDouble).contiguous(),
         shift = o.at("source.offset").contiguous(),
         colors = o.at("source.colors").contiguous();
    for (int64_t i = 0; i < ids.numel(); ++i) {
      int id = ids.data_ptr<int>()[i];
      double point[3];
      for (int j = 0; j < 3; ++j)
        point[j] =
            points.data_ptr<double>()[id * 3 + j] + shift.data_ptr<double>()[j];
      if (!sphere(scene, point, scalar(o, "source.radius"),
                  colors.data_ptr<float>() + i * 4))
        break;
    }
  }
}
} // namespace
void configure_view_model(mjModel *model, const Value &options) {
  for (int i = 0; i < model->ngeom; ++i)
    if (model->geom_type[i] == mjGEOM_PLANE)
      model->geom_pos[i * 3 + 2] = 0.;
  std::set<int> visual;
  for (int i = 0; i < model->ngeom; ++i)
    if (model->geom_type[i] != mjGEOM_PLANE &&
        (model->geom_group[i] == 1 ||
         (!model->geom_contype[i] && !model->geom_conaffinity[i])))
      visual.insert(model->geom_bodyid[i]);
  for (int i = 0; i < model->ngeom; ++i)
    if (model->geom_type[i] != mjGEOM_PLANE && model->geom_group[i] != 1 &&
        (model->geom_contype[i] || model->geom_conaffinity[i]) &&
        visual.contains(model->geom_bodyid[i]))
      model->geom_rgba[i * 4 + 3] =
          flag(options, "show_collision_geoms", false)
              ? std::clamp(number(options, "collision_geom_alpha", .22), 0., 1.)
              : 0.;
}
void draw_view_overlays(mjvScene &scene, const mjModel *model,
                        const mjData *data, const Cache &fields,
                        int64_t frame) {
  Tensors tensors;
  for (auto &[name, a] : fields)
    tensors[name] = array_tensor(a);
  draw(scene, model, data, tensors, frame);
}
void render_view_frames(const std::filesystem::path &xml, const Array &qpos,
                        const Value &options, const Cache &overlays,
                        const ViewFrameSink &sink) {
  int width = number(options, "record_width", 1920),
      height = number(options, "record_height", 1080);
  if (width <= 0 || height <= 0)
    throw Error("ValueError", "record dimensions must be positive");
  char error[2048]{};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if (!model)
    throw Error("ValueError", error);
  configure_view_model(model.get(), options);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(
      mj_makeData(model.get()), mj_deleteData);
  auto q = array_tensor(qpos).to(at::kDouble).contiguous();
  if (q.dim() != 2 || q.size(1) != model->nq || q.size(1) < 3)
    throw Error("ValueError", "Viewer qpos width mismatch");
  Tensors o;
  for (auto &[name, a] : overlays)
    o[name] = array_tensor(a);
  size_t needed = 128;
  if (o.contains("source.slot_ids"))
    needed += o.at("source.slot_ids").numel();
  if (o.contains("robot.slot_ids"))
    needed += o.at("robot.slot_ids").numel();
  if (o.contains("ground.capacity"))
    needed += scalar(o, "ground.capacity");
  model->vis.global.offwidth = width;
  model->vis.global.offheight = height;
  EglContext gl;
  mjvScene scene;
  mjv_defaultScene(&scene);
  mjv_makeScene(model.get(), &scene,
                std::max(size_t(1024), model->ngeom + needed + 256));
  struct FreeScene {
    mjvScene *p;
    ~FreeScene() { mjv_freeScene(p); }
  } free_scene{&scene};
  mjrContext context;
  mjr_defaultContext(&context);
  mjr_makeContext(model.get(), &context, mjFONTSCALE_150);
  struct FreeContext {
    mjrContext *p;
    ~FreeContext() { mjr_freeContext(p); }
  } free_context{&context};
  mjvOption option;
  mjv_defaultOption(&option);
  mjvCamera camera;
  mjv_defaultCamera(&camera);
  camera.type = mjCAMERA_FREE;
  auto initial = prepare_view_camera(qpos, options);
  auto look = array_tensor(initial[0].second);
  double distance = array_tensor(initial[1].second).item<double>();
  std::array<double, 3> fixed;
  std::copy_n(look.data_ptr<double>(), 3, fixed.begin());
  ViewCameraState state;
  state.lookat = fixed;
  state.distance = distance;
  state.azimuth = number(options, "camera_azimuth", -135.);
  state.elevation = number(options, "camera_elevation", -18.);
  std::vector<std::byte> raw(size_t(width) * height * 3), flipped(raw.size());
  mjrRect viewport{0, 0, width, height};
  for (int64_t frame = 0; frame < q.size(0); ++frame) {
    std::copy_n(q.data_ptr<double>() + frame * q.size(1), model->nq,
                data->qpos);
    mj_forward(model.get(), data.get());
    std::array<double, 3> center;
    std::copy_n(data->qpos, 3, center.begin());
    update_view_camera(state, options, center, fixed, distance, frame);
    std::copy(state.lookat.begin(), state.lookat.end(), camera.lookat);
    camera.distance = state.distance;
    camera.azimuth = state.azimuth;
    camera.elevation = state.elevation;
    mjv_updateScene(model.get(), data.get(), &option, nullptr, &camera,
                    mjCAT_ALL, &scene);
    draw(scene, model.get(), data.get(), o, frame);
    audit_scene(scene, frame);
    mjr_render(viewport, &scene, &context);
    mjr_readPixels(reinterpret_cast<unsigned char *>(raw.data()), nullptr,
                   viewport, &context);
    for (int y = 0; y < height; ++y)
      std::memcpy(flipped.data() + size_t(y) * width * 3,
                  raw.data() + size_t(height - 1 - y) * width * 3,
                  size_t(width) * 3);
    sink(frame, flipped);
  }
}
} // namespace umr
