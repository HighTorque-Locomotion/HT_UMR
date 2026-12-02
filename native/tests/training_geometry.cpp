#include "umr/training_geometry.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  at::set_num_threads(1);
  auto arrays = umr::load_cache(argv[1]);
  auto input = umr::array_tensor(arrays.at(0).second);
  if (std::string(argv[3]) == "geodesic") {
    auto edges = umr::training_geodesic_edges(
        input[0], umr::array_tensor(arrays.at(1).second),
        umr::array_tensor(arrays.at(2).second),
        umr::array_tensor(arrays.at(3).second), std::stoll(argv[5]));
    umr::save_cache(argv[2], {{"edges", umr::tensor_array(edges)}});
    return 0;
  }
  auto normalized = umr::normalize_training_points(input, argv[3]);
  auto order = umr::sort_training_template(normalized.points[0], argv[4]);
  auto sorted = normalized.points[0].index_select(0, order.to(at::kLong));
  auto edges = umr::training_knn_edges(sorted, std::stoll(argv[5]));
  umr::save_cache(argv[2], {{"points", umr::tensor_array(normalized.points)},
                            {"centers", umr::tensor_array(normalized.centers)},
                            {"scales", umr::tensor_array(normalized.scales)},
                            {"order", umr::tensor_array(order)},
                            {"edges", umr::tensor_array(edges)}});
}
