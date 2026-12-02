#include "umr/training_exterior.hpp"
#include "umr/numerics.hpp"
#include "umr/smplx.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#ifdef UMR_EMBREE
#include <embree4/rtcore.h>
#endif
namespace umr {
namespace {
using V = std::array<double, 3>;
V minus(const V &a, const V &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
double scalar(const V &a, const V &b) {
  return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}
V unit(V v, bool float_square = false) {
  V squares;
  for (int i = 0; i < 3; ++i)
    squares[i] = float_square ? double(float(v[i]) * float(v[i])) : v[i] * v[i];
  const double ones[3] = {1, 1, 1};
  double length = std::sqrt(dot(squares.data(), 1, ones, 1, 3));
  double inverse = length > 1e-13 ? std::pow(length, -1.) : length;
  for (auto &x : v)
    x *= inverse;
  return v;
}
#ifdef UMR_EMBREE
class Scene {
  std::unique_ptr<std::remove_pointer_t<RTCDevice>, decltype(&rtcReleaseDevice)>
      device{nullptr, rtcReleaseDevice};
  std::unique_ptr<std::remove_pointer_t<RTCScene>, decltype(&rtcReleaseScene)>
      scene{nullptr, rtcReleaseScene};

public:
  V origin;
  double scale, diagonal;
  Scene(at::Tensor vertices, at::Tensor faces) {
    auto *v = vertices.data_ptr<double>();
    auto *f = faces.data_ptr<int>();
    V high;
    std::copy_n(v, 3, origin.begin());
    high = origin;
    for (int64_t i = 0; i < vertices.size(0); ++i)
      for (int j = 0; j < 3; ++j) {
        origin[j] = std::min(origin[j], v[i * 3 + j]);
        high[j] = std::max(high[j], v[i * 3 + j]);
      }
    auto extent = minus(high, origin);
    diagonal = norm3(extent.data());
    scale = 100. / diagonal;
    device.reset(rtcNewDevice(nullptr));
    if (!device)
      throw Error("RuntimeError", "Embree device creation failed");
    if (rtcGetDeviceProperty(device.get(), RTC_DEVICE_PROPERTY_VERSION) !=
        40400) {
      throw Error("RuntimeError",
                  "Exact surface sampling requires Embree 4.4.0");
    }
    scene.reset(rtcNewScene(device.get()));
    if (!scene)
      throw Error("RuntimeError", "Embree scene creation failed");
    rtcSetSceneFlags(scene.get(), RTC_SCENE_FLAG_ROBUST);
    std::unique_ptr<std::remove_pointer_t<RTCGeometry>,
                    decltype(&rtcReleaseGeometry)>
        geometry(rtcNewGeometry(device.get(), RTC_GEOMETRY_TYPE_TRIANGLE),
                 rtcReleaseGeometry);
    if (!geometry)
      throw Error("RuntimeError", "Embree geometry creation failed");
    auto *target = static_cast<float *>(rtcSetNewGeometryBuffer(
        geometry.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
        4 * sizeof(float), vertices.size(0)));
    if (!target)
      throw Error("RuntimeError", "Embree vertex buffer allocation failed");
    for (int64_t i = 0; i < vertices.size(0); ++i)
      for (int j = 0; j < 3; ++j)
        target[i * 4 + j] = (v[i * 3 + j] - origin[j]) * scale;
    auto *indices = static_cast<unsigned *>(rtcSetNewGeometryBuffer(
        geometry.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
        3 * sizeof(unsigned), faces.size(0)));
    if (!indices)
      throw Error("RuntimeError", "Embree index buffer allocation failed");
    for (int64_t i = 0; i < faces.numel(); ++i)
      indices[i] = f[i];
    rtcCommitGeometry(geometry.get());
    rtcAttachGeometry(scene.get(), geometry.get());
    geometry.reset();
    rtcCommitScene(scene.get());
    if (rtcGetDeviceError(device.get()) != RTC_ERROR_NONE)
      throw Error("RuntimeError", "Embree geometry construction failed");
  }
  int hit(const V &start, const V &direction) {
    RTCRayHit ray{};
    ray.ray.org_x = (start[0] - origin[0]) * scale;
    ray.ray.org_y = (start[1] - origin[1]) * scale;
    ray.ray.org_z = (start[2] - origin[2]) * scale;
    ray.ray.dir_x = direction[0];
    ray.ray.dir_y = direction[1];
    ray.ray.dir_z = direction[2];
    ray.ray.tnear = 0.f;
    ray.ray.tfar = 1e37f;
    ray.ray.mask = 0xffffffff;
    ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    ray.hit.primID = RTC_INVALID_GEOMETRY_ID;
    ray.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
    rtcIntersect1(scene.get(), &ray, nullptr);
    return ray.hit.geomID == RTC_INVALID_GEOMETRY_ID ? -1 : int(ray.hit.primID);
  }
};
#endif
} // namespace
at::Tensor training_embree_hits(at::Tensor vertices, at::Tensor faces,
                                at::Tensor origins, at::Tensor directions) {
#ifdef UMR_EMBREE
  Scene scene(vertices.to(at::kDouble).contiguous(),
              faces.to(at::kInt).contiguous());
  origins = origins.to(at::kDouble).contiguous();
  directions = directions.to(at::kDouble).contiguous();
  auto output = at::empty({origins.size(0)}, at::kInt);
  for (int64_t i = 0; i < origins.size(0); ++i) {
    V o, d;
    std::copy_n(origins.data_ptr<double>() + i * 3, 3, o.begin());
    std::copy_n(directions.data_ptr<double>() + i * 3, 3, d.begin());
    output.data_ptr<int>()[i] = scene.hit(o, d);
  }
  return output;
#else
  throw Error("RuntimeError", "Native Embree library required");
#endif
}
std::vector<bool> training_exterior_mask(at::Tensor vertices, at::Tensor faces,
                                         const std::vector<V> &points,
                                         const std::vector<V> &normals,
                                         const std::vector<int> &ids,
                                         const SurfaceSamplingOptions &o,
                                         Cache *trace) {
#ifndef UMR_EMBREE
  throw Error(
      "RuntimeError",
      "Exterior surface sampling requires the pinned native Embree library");
#else
  Scene scene(vertices, faces);
  auto *v = vertices.data_ptr<double>();
  auto *f = faces.data_ptr<int>();
  std::vector<bool> visible(points.size());
  if (o.exterior_method == "first_hit") {
    std::map<int, int> counts;
    for (int id : ids)
      counts.emplace(id, 0);
    std::vector<double> trace_origins, trace_directions;
    double distance = o.ray_distance > 0. ? o.ray_distance
                                          : std::max(2. * scene.diagonal, 1.);
    for (double x : {-1., 0., 1.})
      for (double y : {-1., 0., 1.})
        for (double z : {-1., 0., 1.}) {
          if (x == 0. && y == 0. && z == 0.)
            continue;
          V view = {x, y, z};
          double length = norm3(view.data());
          for (auto &a : view)
            a /= length;
          V dir = {double(float(-view[0])), double(float(-view[1])),
                   double(float(-view[2]))};
          dir = unit(dir, true);
          for (auto &[id, count] : counts) {
            V start;
            for (int j = 0; j < 3; ++j) {
              double center =
                  ((v[f[id * 3] * 3 + j] + v[f[id * 3 + 1] * 3 + j]) +
                   v[f[id * 3 + 2] * 3 + j]) /
                  3.;
              start[j] = float((center + view[j] * distance) +
                               (-view[j]) * o.ray_offset);
            }
            if (trace) {
              trace_origins.insert(trace_origins.end(), start.begin(),
                                   start.end());
              trace_directions.insert(trace_directions.end(), dir.begin(),
                                      dir.end());
            }
            count += scene.hit(start, dir) == id;
          }
        }
    if (trace) {
      trace->emplace_back(
          "origins", tensor_array(at::from_blob(
                         trace_origins.data(),
                         {int64_t(trace_origins.size() / 3), 3}, at::kDouble)));
      trace->emplace_back(
          "directions",
          tensor_array(at::from_blob(trace_directions.data(),
                                     {int64_t(trace_directions.size() / 3), 3},
                                     at::kDouble)));
    }
    for (size_t i = 0; i < ids.size(); ++i)
      visible[i] = counts.at(ids[i]) >= 2;
    return visible;
  }
  if (o.exterior_method != "normal_occlusion")
    throw Error("ValueError",
                "Unknown exterior surface method: " + o.exterior_method);
  std::vector<V> plane_normals(faces.size(0)), plane_origins(faces.size(0));
  for (int64_t i = 0; i < faces.size(0); ++i) {
    V a, b;
    std::copy_n(v + f[i * 3] * 3, 3, plane_origins[i].begin());
    for (int j = 0; j < 3; ++j) {
      a[j] = v[f[i * 3 + 1] * 3 + j] - plane_origins[i][j];
      b[j] = v[f[i * 3 + 2] * 3 + j] - plane_origins[i][j];
    }
    plane_normals[i] =
        unit({a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
              a[0] * b[1] - a[1] * b[0]});
  }
  for (size_t i = 0; i < points.size(); ++i) {
    V normalized = normals[i];
    double length = std::max(std::sqrt(scalar(normalized, normalized)), 1e-12);
    for (auto &a : normalized)
      a /= length;
    for (double sign : {1., -1.}) {
      V signed_dir, initial;
      for (int j = 0; j < 3; ++j) {
        signed_dir[j] = normalized[j] * sign;
        initial[j] = points[i][j] + signed_dir[j] * o.ray_offset;
      }
      V dir = unit(signed_dir), start = initial;
      double offset = std::max(1e-8, scene.diagonal * 1e-6);
      V step;
      for (int j = 0; j < 3; ++j)
        step[j] = dir[j] * offset;
      int last = -1;
      bool occluded = false;
      for (int depth = 0; depth < 100; ++depth) {
        int hit = scene.hit(start, dir);
        if (hit < 0)
          break;
        if (hit == last) {
          for (int j = 0; j < 3; ++j) {
            step[j] *= 2.;
            start[j] += step[j];
          }
          continue;
        }
        last = hit;
        double denominator = scalar(dir, plane_normals[hit]);
        if (std::abs(denominator) <= 1e-5)
          break;
        double distance =
            scalar(minus(plane_origins[hit], start), plane_normals[hit]) /
            denominator;
        V location;
        for (int j = 0; j < 3; ++j)
          location[j] = dir[j] * distance + start[j];
        double along = scalar(minus(location, initial), signed_dir);
        if (along > 0. && along <= o.occlusion_distance) {
          occluded = true;
          break;
        }
        for (int j = 0; j < 3; ++j) {
          start[j] = location[j] + step[j];
          step[j] = dir[j] * offset;
        }
      }
      visible[i] = visible[i] || !occluded;
    }
  }
  return visible;
#endif
}
} // namespace umr
