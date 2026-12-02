#include "umr/training_surface.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 9)
    return 2;
  at::set_num_threads(1);
  auto data = umr::load_cache(argv[1]);
  umr::SurfaceSamplingOptions o;
  o.points = std::stoll(argv[3]);
  o.seed = std::stoull(argv[4]);
  o.oversample = std::stoll(argv[5]);
  o.curvature_weight = std::stod(argv[6]);
  o.curvature_power = std::stod(argv[7]);
  o.exterior = std::string(argv[8]) != "none";
  o.exterior_method = argv[8];
  auto [p, f] = umr::sample_training_surface(
      umr::array_tensor(data[0].second), umr::array_tensor(data[1].second), o);
  umr::save_cache(argv[2], {{"points", umr::tensor_array(p)},
                            {"faces", umr::tensor_array(f)}});
}
