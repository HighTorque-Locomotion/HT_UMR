// RGB Lanczos resampling follows Pillow 13.0.0 src/libImaging/Resample.c.
// Pillow copyright/license: native/reference/Pillow-LICENSE.txt.
#include "umr/viser_image.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
namespace umr {
namespace {
size_t size(int w, int h, int c) {
  if (w <= 0 || h <= 0 || (c != 3 && c != 4))
    throw Error("RuntimeError", "Invalid image dimensions/channels");
  if (size_t(w) > SIZE_MAX / size_t(h) / size_t(c))
    throw Error("MemoryError", "Image allocation overflow");
  return size_t(w) * h * c;
}
void validate(const ViserImage &i) {
  if (i.pixels.size() != size(i.width, i.height, i.channels))
    throw Error("RuntimeError", "Invalid image storage length");
}
struct Coeff {
  int start;
  std::vector<int32_t> weights;
};
double sinc(double x) {
  if (x == 0)
    return 1.;
  x = x * 3.141592653589793;
  return std::sin(x) / x;
}
double lanczos(double x) {
  return -3. <= x && x < 3. ? sinc(x) * sinc(x / 3.) : 0.;
}
std::vector<Coeff> coefficients(int input, int output) {
  double scale = double(float(input)) / output,
         filterscale = std::max(scale, 1.), support = 3. * filterscale,
         inv = 1. / filterscale;
  std::vector<Coeff> result;
  result.reserve(output);
  for (int i = 0; i < output; ++i) {
    double center = (i + .5) * scale;
    int start = std::max(int(center - support + .5), 0),
        end = std::min(int(center + support + .5), input);
    std::vector<double> raw;
    double total = 0.;
    for (int x = 0; x < end - start; ++x) {
      double w = lanczos((x + start - center + .5) * inv);
      raw.push_back(w);
      total += w;
    }
    Coeff c{start, {}};
    for (auto w : raw) {
      if (total != 0)
        w /= total;
      c.weights.push_back(int32_t((w < 0 ? -.5 : .5) + w * (1 << 22)));
    }
    result.push_back(std::move(c));
  }
  return result;
}
ViserImage pass(const ViserImage &in, int output, bool horizontal) {
  int w = horizontal ? output : in.width, h = horizontal ? in.height : output;
  ViserImage out{w, h, 3, std::vector<uint8_t>(size(w, h, 3))};
  auto coeff = coefficients(horizontal ? in.width : in.height, output);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      auto &c = coeff[horizontal ? x : y];
      for (int channel = 0; channel < 3; ++channel) {
        int32_t sum = 1 << 21;
        for (size_t k = 0; k < c.weights.size(); ++k) {
          int sx = horizontal ? c.start + int(k) : x,
              sy = horizontal ? y : c.start + int(k);
          sum += in.pixels[(size_t(sy) * in.width + sx) * 3 + channel] *
                 c.weights[k];
        }
        out.pixels[(size_t(y) * w + x) * 3 + channel] =
            std::clamp(sum >> 22, 0, 255);
      }
    }
  return out;
}
} // namespace
ViserImage viser_rgb_frame(const ViserImage &in, int width, int height) {
  validate(in);
  if (in.width != width || in.height != height)
    throw Error("RuntimeError",
                "Unexpected recording frame size: " + std::to_string(in.width) +
                    "x" + std::to_string(in.height) + " (expected " +
                    std::to_string(width) + "x" + std::to_string(height) + ")");
  if (in.channels == 3)
    return in;
  ViserImage out{width, height, 3,
                 std::vector<uint8_t>(size(width, height, 3))};
  for (size_t i = 0; i < out.pixels.size() / 3; ++i) {
    float alpha = float(in.pixels[i * 4 + 3]) / 255.f;
    for (int k = 0; k < 3; ++k) {
      float a = float(in.pixels[i * 4 + k]) * alpha, b = 255.f * (1.f - alpha),
            value = a + b;
      out.pixels[i * 3 + k] =
          uint8_t(std::clamp(std::nearbyint(value), 0.f, 255.f));
    }
  }
  return out;
}
ViserImage viser_resize_lanczos(const ViserImage &input, int width,
                                int height) {
  validate(input);
  size(width, height, 3);
  if (input.channels != 3)
    throw Error("ValueError", "Lanczos snapshot input must be RGB");
  bool horizontal_first =
      !((input.height - height) > 0 &&
        (int64_t(input.height) - height) > (int64_t(input.width) - width) * 2);
  ViserImage result = input;
  if (horizontal_first) {
    if (width != result.width)
      result = pass(result, width, true);
    if (height != result.height)
      result = pass(result, height, false);
  } else {
    if (height != result.height)
      result = pass(result, height, false);
    if (width != result.width)
      result = pass(result, width, true);
  }
  return result;
}
} // namespace umr
