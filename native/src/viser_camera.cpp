#include "umr/viser_camera.hpp"
#include "umr/numerics.hpp"
#include <algorithm>
#include <cmath>
namespace umr {
namespace {
bool close(ViserPoint a, ViserPoint b) {
  for (int i = 0; i < 3; ++i)
    if (!(a[i] == b[i] ||
          (std::isfinite(b[i]) &&
           std::abs(a[i] - b[i]) <= 1e-8 + 1e-5 * std::abs(b[i]))))
      return false;
  return true;
}
Value vector(ViserPoint a) {
  auto v = Value::array();
  for (auto x : a)
    v.items.push_back(Value::floating(x));
  return v;
}
} // namespace
ViserPoint viser_camera_position(ViserPoint lookat, double distance,
                                 double azimuth, double elevation) {
  constexpr double degree = 0.017453292519943295;
  azimuth *= degree;
  elevation *= degree;
  ViserPoint offset{std::cos(elevation) * std::cos(azimuth),
                    std::cos(elevation) * std::sin(azimuth),
                    -std::sin(elevation)};
  for (int i = 0; i < 3; ++i)
    lookat[i] += distance * offset[i];
  return lookat;
}
namespace {
void camera_message(Value &messages, const char *type, const char *field,
                    ViserPoint value) {
  auto m = Value::object();
  m.set("type", Value::string(type));
  m.set(field, vector(value));
  m.set("initial", Value::logical(false));
  messages.items.push_back(m);
}
void finite(ViserPoint p) {
  for (auto x : p)
    if (!std::isfinite(x))
      throw Error("ValueError", "Camera vector must be finite");
}
} // namespace
namespace {
using Quat = std::array<double, 4>;
Quat multiply(Quat a, Quat b) {
  auto [w0, x0, y0, z0] = a;
  auto [w1, x1, y1, z1] = b;
  return {-x0 * x1 - y0 * y1 - z0 * z1 + w0 * w1,
          x0 * w1 + y0 * z1 - z0 * y1 + w0 * x1,
          -x0 * z1 + y0 * w1 + z0 * x1 + w0 * y1,
          x0 * y1 - y0 * x1 + z0 * w1 + w0 * z1};
}
ViserPoint previous_up(Quat q) {
  double norm = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3];
  double scale = std::sqrt(2. / norm);
  for (auto &x : q)
    x *= scale;
  return {-(q[1] * q[2] - q[3] * q[0]), -(1. - q[1] * q[1] - q[3] * q[3]),
          -(q[2] * q[3] + q[1] * q[0])};
}
} // namespace
void ViserCameraState::update_orientation() {
  if (!client_position || !client_lookat || !client_up)
    return;
  finite(*client_position);
  finite(*client_lookat);
  finite(*client_up);
  ViserPoint z;
  for (int i = 0; i < 3; ++i)
    z[i] = (*client_lookat)[i] - (*client_position)[i];
  double zn = norm3(z.data());
  if (zn == 0)
    throw Error("ValueError",
                "Camera look_at cannot equal position (zero look distance).");
  for (auto &x : z)
    x /= zn;
  auto perpendicular = [&](ViserPoint up) {
    ViserPoint tangent;
    for (int i = 0; i < 3; ++i)
      tangent[i] = z[i] * 3.141592653589793;
    double theta =
        std::sqrt((tangent[0] * tangent[0] + tangent[1] * tangent[1]) +
                  tangent[2] * tangent[2]);
    double factor = std::sin(.5 * theta) / theta;
    Quat r{std::cos(.5 * theta), factor * tangent[0], factor * tangent[1],
           factor * tangent[2]};
    auto rotated = multiply(multiply(r, {0, up[0], up[1], up[2]}),
                            {r[0], -r[1], -r[2], -r[3]});
    ViserPoint y{rotated[1], rotated[2], rotated[3]};
    double projection = dot(z.data(), 1, y.data(), 1, 3);
    for (int i = 0; i < 3; ++i)
      y[i] = y[i] - projection * z[i];
    return y;
  };
  auto y = perpendicular(*client_up);
  double yn = norm3(y.data());
  if (yn == 0) {
    if (norm3(client_up->data()) == 0)
      throw Error("ValueError", "Camera up_direction must be nonzero.");
    y = perpendicular(previous_up(client_wxyz));
    yn = norm3(y.data());
    if (!std::isfinite(yn) || yn < 1e-8) {
      ViserPoint axis{};
      int index = 0;
      for (int i = 1; i < 3; ++i)
        if (std::abs(z[i]) < std::abs(z[index]))
          index = i;
      axis[index] = 1;
      y = perpendicular(axis);
      yn = norm3(y.data());
    }
  }
  for (auto &v : y)
    v /= yn;
  ViserPoint x{y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2],
               y[0] * z[1] - y[1] * z[0]};
  double t;
  Quat q;
  if (z[2] < 0) {
    if (x[0] > y[1]) {
      t = 1 + x[0] - y[1] - z[2];
      q = {y[2] - z[1], t, x[1] + y[0], z[0] + x[2]};
    } else {
      t = 1 - x[0] + y[1] - z[2];
      q = {z[0] - x[2], x[1] + y[0], t, y[2] + z[1]};
    }
  } else {
    if (x[0] < -y[1]) {
      t = 1 - x[0] - y[1] + z[2];
      q = {x[1] - y[0], z[0] + x[2], y[2] + z[1], t};
    } else {
      t = 1 + x[0] + y[1] + z[2];
      q = {t, y[2] - z[1], z[0] - x[2], x[1] - y[0]};
    }
  }
  double root = std::sqrt(t);
  for (auto &v : q)
    v = v * .5 / root;
  client_wxyz = q;
}
void ViserCameraState::set_client_lookat(ViserPoint value) {
  if (!client_lookat || !client_position || !client_up)
    return;
  if (close(*client_lookat, value))
    return;
  finite(value);
  finite(*client_position);
  finite(*client_up);
  if (value == *client_position)
    throw Error("ValueError",
                "Camera look_at cannot equal position (zero look distance).");
  if (*client_up == ViserPoint{0, 0, 0})
    throw Error("ValueError", "Camera up_direction must be nonzero.");
  auto old = *client_lookat;
  client_lookat = value;
  try {
    update_orientation();
  } catch (...) {
    client_lookat = old;
    throw;
  }
  camera_message(messages, "SetCameraLookAtMessage", "look_at", value);
}
void ViserCameraState::set_client_position(ViserPoint value) {
  if (!client_position || !client_lookat)
    return;
  finite(value);
  if (close(value, *client_position))
    return;
  ViserPoint look;
  for (int i = 0; i < 3; ++i)
    look[i] = (*client_lookat)[i] + (value[i] - (*client_position)[i]);
  client_position = value;
  camera_message(messages, "SetCameraPositionMessage", "position", value);
  set_client_lookat(look);
}
void ViserCameraState::set_client_up(ViserPoint value) {
  if (!client_up || close(*client_up, value))
    return;
  finite(value);
  if (value == ViserPoint{0, 0, 0})
    throw Error("ValueError", "Camera up_direction must be nonzero.");
  auto old = *client_up;
  client_up = value;
  try {
    update_orientation();
  } catch (...) {
    client_up = old;
    throw;
  }
  camera_message(messages, "SetCameraUpDirectionMessage", "position", value);
}
void ViserCameraState::initialize_client() {
  set_client_position(initial_position);
  set_client_lookat(initial_lookat);
  set_client_up({0, 0, 1});
}
void ViserCameraState::reset_nonroot() {
  if (!client_position || !client_lookat || !client_up)
    return;
  if (!close(*client_position, initial_position))
    set_client_position(initial_position);
  if (!close(*client_lookat, initial_lookat))
    set_client_lookat(initial_lookat);
  if (!close(*client_up, ViserPoint{0, 0, 1}))
    set_client_up({0, 0, 1});
}
void ViserCameraState::toggle_follow() {
  bool enabled = !follow;
  if (enabled) {
    if (mode == "root") {
      if (client_lookat)
        anchor = *client_lookat;
    } else {
      anchor = initial_lookat;
      reset_nonroot();
    }
  }
  follow = enabled;
}
ViserPoint ViserCameraState::draw(std::optional<ViserPoint> goal, bool reset) {
  if (follow && goal) {
    double s = std::clamp(smooth, 0., .999);
    if (reset || s <= 0)
      target = *goal;
    else
      for (int i = 0; i < 3; ++i)
        target[i] = s * target[i] + (1. - s) * (*goal)[i];
    if (mode == "root") {
      if (client_lookat)
        anchor = *client_lookat;
    } else {
      reset_nonroot();
      anchor = initial_lookat;
    }
    for (int i = 0; i < 3; ++i)
      offset[i] = anchor[i] - target[i];
  }
  ViserPoint out;
  for (int i = 0; i < 3; ++i) {
    volatile float stored = offset[i];
    out[i] = stored;
  }
  return out;
}
} // namespace umr
