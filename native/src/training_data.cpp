#include "umr/training_data.hpp"
#include "umr/value.hpp"
#include <ATen/CPUGeneratorImpl.h>
#include <cmath>
#include <numbers>
extern "C" {
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
at::Tensor augment_correspondence(at::Tensor target, LegacyRandom &numpy,
                                  LegacyRandom &python,
                                  const AugmentationOptions &options) {
  if (target.device() != at::Device(at::kCPU) ||
      target.scalar_type() != at::kFloat || target.dim() != 2 ||
      target.size(1) != 3)
    throw Error("ValueError", "Training source requires CPU float32 Nx3");
  auto source = target.contiguous().clone();
  int64_t n = source.size(0);
  if (options.jitter_rotation) {
    double angle = -.05 + (.05 - (-.05)) * python.uniform();
    float c = std::cos(angle), s = std::sin(angle);
    float rotation[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
    auto rotated = at::empty_like(source);
    if (n == 1)
      cblas_sgemv64_(101, 111, 3, 3, 1.f, rotation, 3, source.data_ptr<float>(),
                     1, 0.f, rotated.data_ptr<float>(), 1);
    else if (n)
      cblas_sgemm64_(101, 111, 112, n, 3, 3, 1.f, source.data_ptr<float>(), 3,
                     rotation, 3, 0.f, rotated.data_ptr<float>(), 3);
    source = rotated;
  }
  auto *data = source.data_ptr<float>();
  if (options.dropout > 0.) {
    std::vector<int64_t> kept, dropped;
    for (int64_t i = 0; i < n; ++i)
      (numpy.uniform() > options.dropout ? kept : dropped).push_back(i);
    if (!dropped.empty()) {
      if (kept.empty())
        throw Error("ValueError",
                    "'a' cannot be empty unless no samples are taken");
      for (auto i : dropped) {
        auto from = kept[numpy.interval(kept.size() - 1)];
        for (int k = 0; k < 3; ++k)
          data[i * 3 + k] = data[from * 3 + k];
      }
    }
  }
  if (options.noise > 0.)
    for (int64_t i = 0; i < n * 3; ++i) {
      float value = numpy.normal();
      data[i] = data[i] + value * float(options.noise);
    }
  auto order = numpy.permutation(n);
  auto result = at::empty_like(source);
  auto *out = result.data_ptr<float>();
  for (int64_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k)
      out[i * 3 + k] = data[order[i] * 3 + k];
  return result;
}
at::Tensor training_epoch_order(int64_t samples) {
  if (samples <= 0)
    throw Error("ValueError", "num_samples should be a positive integer value");
  // DataLoader consumes a base seed before RandomSampler draws its own seed.
  (void)at::empty({}, at::kLong).random_().item<int64_t>();
  int64_t seed = at::empty({}, at::kLong).random_().item<int64_t>();
  auto generator = at::make_generator<at::CPUGeneratorImpl>(uint64_t(seed));
  auto order =
      at::randperm(samples, generator, at::TensorOptions().dtype(at::kLong));
  // RandomSampler generates the final remainder permutation even when the
  // remainder is empty. It affects only its private generator, not global RNG.
  (void)at::randperm(samples, generator, at::TensorOptions().dtype(at::kLong));
  return order;
}
double cosine_learning_rate(double current, double base, double minimum,
                            int64_t period, int64_t epoch) {
  if (epoch == 0)
    return current;
  if (period == 0)
    throw Error("ZeroDivisionError", "integer modulo by zero");
  constexpr double pi = std::numbers::pi;
  if ((epoch - 1 - period) % (2 * period) == 0)
    return current + (base - minimum) * (1. - std::cos(pi / period)) / 2.;
  return (1. + std::cos(pi * epoch / period)) /
             (1. + std::cos(pi * (epoch - 1) / period)) * (current - minimum) +
         minimum;
}
} // namespace umr
