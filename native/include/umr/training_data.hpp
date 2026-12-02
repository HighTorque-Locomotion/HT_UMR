#pragma once
#include "umr/legacy_random.hpp"
#include <ATen/ATen.h>
namespace umr {
struct AugmentationOptions {
  double noise = .002, dropout = 0.;
  bool jitter_rotation = true;
};
at::Tensor augment_correspondence(at::Tensor target, LegacyRandom &numpy,
                                  LegacyRandom &python,
                                  const AugmentationOptions &);
at::Tensor training_epoch_order(int64_t samples);
double cosine_learning_rate(double current, double base, double minimum,
                            int64_t period, int64_t epoch);
} // namespace umr
