#include "umr/slots.hpp"
#include "umr/array.hpp"
#include "umr/config.hpp"
#include "umr/numerics.hpp"
#include "umr/pickle.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
namespace umr {
namespace {
template <class T> T read(const std::byte *p, bool swap) {
  std::array<std::byte, sizeof(T)> bytes;
  std::copy_n(p, sizeof(T), bytes.begin());
  if (swap)
    std::reverse(bytes.begin(), bytes.end());
  T value;
  std::memcpy(&value, bytes.data(), sizeof(T));
  return value;
}
bool swap(const Array &a) {
  return (a.dtype[0] == '>' && std::endian::native == std::endian::little) ||
         (a.dtype[0] == '<' && std::endian::native == std::endian::big);
}
template <class T> std::string float_text(T value) {
  if (std::isnan(value))
    return "nan";
  if (std::isinf(value))
    return value < 0 ? "-inf" : "inf";
  char buffer[64];
  auto r = std::to_chars(buffer, buffer + sizeof(buffer), value,
                         std::chars_format::scientific);
  std::string s(buffer, r.ptr);
  auto e = s.find('e');
  int exponent = std::stoi(s.substr(e + 1));
  if (exponent < -4 || exponent >= 16)
    return s;
  bool negative = s[0] == '-';
  auto digits = s.substr(negative ? 1 : 0, e - (negative ? 1 : 0));
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  int point = exponent + 1;
  std::string out;
  if (point <= 0)
    out = "0." + std::string(-point, '0') + digits;
  else if (size_t(point) >= digits.size())
    out = digits + std::string(point - digits.size(), '0') + ".0";
  else
    out = digits.substr(0, point) + "." + digits.substr(point);
  return negative ? "-" + out : out;
}
float half_value(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000) << 16;
  uint32_t fraction = h & 1023, exponent = (h >> 10) & 31;
  if (exponent == 31)
    return std::bit_cast<float>(sign | 0x7f800000u | (fraction << 13));
  if (!exponent)
    return std::copysign(std::ldexp(float(fraction), -24), sign ? -1.f : 1.f);
  return std::bit_cast<float>(sign | ((exponent + 112) << 23) |
                              (fraction << 13));
}
float numeric_float(const Array &a, const std::byte *p) {
  bool s = swap(a);
  char kind = a.dtype[1];
  size_t width = a.itemsize;
  if (kind == 'c') {
    kind = 'f';
    width /= 2;
  }
  if (kind == 'f') {
    if (width == 2)
      return half_value(read<uint16_t>(p, s));
    if (width == 4)
      return read<float>(p, s);
    if (width == 8)
      return read<double>(p, s);
  }
  if (kind == 'b')
    return read<uint8_t>(p, false) != 0;
  if (kind == 'i') {
    if (width == 1)
      return read<int8_t>(p, s);
    if (width == 2)
      return read<int16_t>(p, s);
    if (width == 4)
      return read<int32_t>(p, s);
    if (width == 8)
      return read<int64_t>(p, s);
  }
  if (kind == 'u') {
    if (width == 1)
      return read<uint8_t>(p, s);
    if (width == 2)
      return read<uint16_t>(p, s);
    if (width == 4)
      return read<uint32_t>(p, s);
    if (width == 8)
      return read<uint64_t>(p, s);
  }
  if (kind == 'S' || kind == 'U') {
    auto scalar = a;
    scalar.data = p;
    scalar.nbytes = scalar.itemsize;
    auto value = unicode_scalar_text(scalar);
    char *end = nullptr;
    float out = std::strtof(value.c_str(), &end);
    if (end == value.c_str())
      throw Error("ValueError", "could not convert string to float");
    while (*end && std::isspace(static_cast<unsigned char>(*end)))
      ++end;
    if (*end)
      throw Error("ValueError", "could not convert string to float");
    return out;
  }
  throw Error("TypeError", "Cannot cast slot points to float32");
}
std::string text(const Array &a, size_t index) {
  auto *p = a.data + index * a.strides.at(0);
  std::string out;
  if (a.dtype[1] == 'U') {
    size_t count = a.itemsize / 4;
    while (count && read<uint32_t>(p + (count - 1) * 4, swap(a)) == 0)
      --count;
    for (size_t i = 0; i < count; ++i) {
      uint32_t c = read<uint32_t>(p + i * 4, swap(a));
      if (c <= 0x7f)
        out += char(c);
      else if (c <= 0x7ff) {
        out += char(0xc0 | (c >> 6));
        out += char(0x80 | (c & 63));
      } else if (c <= 0xffff) {
        out += char(0xe0 | (c >> 12));
        out += char(0x80 | ((c >> 6) & 63));
        out += char(0x80 | (c & 63));
      } else if (c <= 0x10ffff) {
        out += char(0xf0 | (c >> 18));
        out += char(0x80 | ((c >> 12) & 63));
        out += char(0x80 | ((c >> 6) & 63));
        out += char(0x80 | (c & 63));
      } else
        throw std::invalid_argument("invalid Unicode code point in slots");
    }
  } else if (a.dtype[1] == 'S') {
    out.assign(reinterpret_cast<const char *>(p), a.itemsize);
    while (!out.empty() && out.back() == 0)
      out.pop_back();
    for (unsigned char c : out)
      if (c > 127)
        throw std::invalid_argument(
            "non-ASCII byte slot name cannot convert to Unicode");
  } else if (a.dtype[1] == 'O') {
    auto value = decode_pickle({a.data, a.data + a.nbytes})->items.at(index);
    using K = PickleValue::Kind;
    if (value->kind == K::String)
      return value->text;
    if (value->kind == K::BigInteger)
      return value->text;
    if (value->kind == K::Integer)
      return value->text.empty() ? std::to_string(value->integer) : value->text;
    if (value->kind == K::Bool)
      return value->boolean ? "True" : "False";
    if (value->kind == K::Null)
      return "None";
    if (value->kind == K::Float)
      return float_text(value->real);
    throw Error("ValueError", "setting an array element with a sequence");
  } else if (a.dtype[1] == 'b')
    return read<uint8_t>(p, false) ? "True" : "False";
  else if (a.dtype[1] == 'i') {
    if (a.itemsize == 1)
      return std::to_string(read<int8_t>(p, swap(a)));
    if (a.itemsize == 2)
      return std::to_string(read<int16_t>(p, swap(a)));
    if (a.itemsize == 4)
      return std::to_string(read<int32_t>(p, swap(a)));
    return std::to_string(read<int64_t>(p, swap(a)));
  } else if (a.dtype[1] == 'u') {
    if (a.itemsize == 1)
      return std::to_string(read<uint8_t>(p, swap(a)));
    if (a.itemsize == 2)
      return std::to_string(read<uint16_t>(p, swap(a)));
    if (a.itemsize == 4)
      return std::to_string(read<uint32_t>(p, swap(a)));
    return std::to_string(read<uint64_t>(p, swap(a)));
  } else if (a.dtype[1] == 'f') {
    if (a.itemsize == 8)
      return float_text(read<double>(p, swap(a)));
    return float_text(numeric_float(a, p));
  } else
    throw Error("TypeError", "Cannot convert slot name to string");
  return out;
}
double number(const Value &v) {
  if (v.kind == Value::Kind::Float)
    return v.real;
  if (v.kind == Value::Kind::Bool)
    return v.boolean ? 1. : 0.;
  return std::stod(v.text);
}
const Value *get(const Value &v, const char *key) {
  auto *p = v.find(key);
  return p && p->kind != Value::Kind::Null ? p : nullptr;
}
} // namespace
SlotData load_slots(const std::filesystem::path &path, std::string requested,
                    const std::string &field) {
  auto cache = load_cache(path);
  auto array = [&](const std::string &key) -> const Array & {
    for (auto &[name, a] : cache)
      if (name == key)
        return a;
    throw std::invalid_argument("slot field missing: " + key);
  };
  auto &names = array("names");
  std::vector<std::string> decoded;
  for (size_t i = 0; i < names.shape.at(0); ++i)
    decoded.push_back(text(names, i));
  if (requested == "auto")
    requested = std::find(decoded.begin(), decoded.end(), "smplx_neutral") !=
                        decoded.end()
                    ? "smplx_neutral"
                    : decoded.at(0);
  auto it = std::find(decoded.begin(), decoded.end(), requested);
  if (it == decoded.end())
    throw std::invalid_argument("Slot sample not found: " + requested);
  size_t index = it - decoded.begin();
  auto &points = array(field);
  if (points.shape.size() != 3 || points.shape[2] != 3 ||
      index >= points.shape[0])
    throw std::invalid_argument("slot points require shape (samples,slots,3)");
  SlotData result;
  result.name = requested;
  result.center_mode = "unknown";
  for (auto &[name, a] : cache)
    if (name == "center_modes")
      result.center_mode = text(a, index);
  for (size_t i = 0; i < points.shape[1]; ++i) {
    Float3 point;
    for (int k = 0; k < 3; ++k) {
      auto *p = points.data + index * points.strides[0] +
                i * points.strides[1] + k * points.strides[2];
      point[k] = numeric_float(points, p);
    }
    result.points.push_back(point);
  }
  return result;
}
namespace {
std::unique_ptr<mjData, decltype(&mj_deleteData)>
sample_data(const mjModel *m, const Value &config,
            const std::string &source_type) {
  auto robot = robot_config(config);
  std::string pose = source_type == "soma" ? "tpose"
                     : get(robot, "sample_pose")
                         ? get(robot, "sample_pose")->text
                         : "tpose";
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(mj_makeData(m),
                                                         mj_deleteData);
  mj_resetData(m, data.get());
  bool apply =
      pose != "default" && pose != "none" && pose != "raw" && pose != "off";
  if (apply) {
    auto *values = get(robot, (pose + "_qpos").c_str());
    if (!values)
      values = get(robot, "tpose_qpos");
    if (values) {
      if (values->kind != Value::Kind::Object)
        throw std::invalid_argument("robot qpos values must be an object");
      for (auto &[name, value] : values->entries) {
        int joint = mj_name2id(m, mjOBJ_JOINT, name.c_str());
        if (joint >= 0)
          data->qpos[m->jnt_qposadr[joint]] = number(value);
      }
    }
    if (auto *mimic = get(robot, "mimic_qpos"))
      for (auto &[name, spec] : mimic->entries) {
        std::string source;
        double multiplier = 1.;
        if (spec.kind == Value::Kind::Object) {
          auto *s = get(spec, "source");
          if (!s || !s->truth())
            continue;
          source = s->text;
          if (auto *v = get(spec, "multiplier"))
            multiplier = number(*v);
        } else if (spec.kind == Value::Kind::Array && spec.items.size() == 2) {
          source = spec.items[0].text;
          multiplier = number(spec.items[1]);
        } else
          continue;
        int target = mj_name2id(m, mjOBJ_JOINT, name.c_str()),
            origin = mj_name2id(m, mjOBJ_JOINT, source.c_str());
        if (target >= 0 && origin >= 0)
          data->qpos[m->jnt_qposadr[target]] =
              multiplier * data->qpos[m->jnt_qposadr[origin]];
      }
  }
  mj_forward(m, data.get());
  return data;
}
} // namespace
std::vector<double> robot_sample_qpos(const mjModel *m, const Value &config,
                                      const std::string &type) {
  auto data = sample_data(m, config, type);
  return {data->qpos, data->qpos + m->nq};
}
SlotTemplate bind_robot_slots(const mjModel *m, const Value &config,
                              const std::vector<Float3> &points,
                              const std::string &source_type, int nearest_k,
                              bool project) {
  auto robot = robot_config(config);
  auto data = sample_data(m, config, source_type);
  auto geoms = surface_geoms(m, get(robot, "visual_geom_policy")
                                    ? get(robot, "visual_geom_policy")->text
                                    : "auto");
  auto mesh = collect_root_mesh(m, data.get(), geoms,
                                *robot.find("point_cloud_center"));
  std::array<float, 9> transform = {0, 0, 1, 1, 0, 0, 0, 1, 0};
  if (auto *frame = get(robot, "frame_transform"))
    if (auto *matrix = get(*frame, "smpl_to_robot_root_matrix")) {
      if (matrix->kind != Value::Kind::Array || matrix->items.size() != 3)
        throw std::invalid_argument("frame transform must be 3x3");
      for (int i = 0; i < 3; ++i) {
        if (matrix->items[i].items.size() != 3)
          throw std::invalid_argument("frame transform must be 3x3");
        for (int j = 0; j < 3; ++j)
          transform[i * 3 + j] = number(matrix->items[i].items[j]);
      }
    }
  return bind_robot_mesh(m, data.get(), mesh, points, transform, nearest_k,
                         project);
}
std::vector<Float3> robot_reference_normals(const mjModel *m,
                                            const Value &config,
                                            const SlotTemplate &t,
                                            const std::string &source_type) {
  auto data = sample_data(m, config, source_type);
  auto robot = robot_config(config);
  auto center =
      point_cloud_center(m, data.get(), *robot.find("point_cloud_center"));
  std::vector<int> ids(t.geom_ids.size());
  std::iota(ids.begin(), ids.end(), 0);
  auto normals = template_world(data.get(), t, ids, true);
  auto root = matmul(
      {reinterpret_cast<double *>(normals.data()), normals.size(), 3, 3, 1},
      {center.rotation.data(), 3, 3, 3, 1});
  std::vector<Float3> out;
  for (size_t i = 0; i < ids.size(); ++i) {
    double norm = std::max(row_norm3(root.data() + i * 3), 1e-12);
    Vec3 first;
    for (int k = 0; k < 3; ++k)
      first[k] = static_cast<float>(root[i * 3 + k] / norm);
    norm = std::max(row_norm3(first.data()), 1e-12);
    for (auto &x : first)
      x /= norm;
    out.push_back({static_cast<float>(first[1]), static_cast<float>(first[2]),
                   static_cast<float>(first[0])});
  }
  return out;
}
} // namespace umr
