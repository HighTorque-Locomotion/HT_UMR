#include "umr/scipy_rotation.hpp"
#include "umr/array.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto arrays = umr::load_cache(argv[1]);
  auto &a = arrays[0].second;
  size_t n = a.nbytes / (9 * sizeof(double));
  std::vector<std::byte> data(n * 4 * sizeof(double));
  for (size_t i = 0; i < n; ++i) {
    auto q = umr::scipy_matrix_quaternion_wxyz(
        reinterpret_cast<const double *>(a.data) + i * 9);
    std::memcpy(data.data() + i * 4 * sizeof(double), q.data(),
                4 * sizeof(double));
  }
  umr::save_cache(argv[2],
                  {{"quaternions",
                    umr::make_array("<f8", {n, 4}, false, std::move(data))}});
}
