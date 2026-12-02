#include "umr/soma_quaternion.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--invalid-shapes") {
    int caught = 0;
    try {
      umr::soma_quaternion_multiply(at::zeros({2, 3}), at::zeros({2, 3}));
    } catch (const c10::Error &) {
      ++caught;
    }
    try {
      umr::soma_rodrigues(at::zeros({2, 2}));
    } catch (const c10::Error &) {
      ++caught;
    }
    return caught == 2 ? 0 : 1;
  }
  if (argc != 4)
    return 2;
  at::set_num_threads(1);
  at::Device d(argv[1]);
  auto raw = umr::load_cache(argv[2]);
  std::map<std::string, umr::Array> a(raw.begin(), raw.end());
  auto get = [&](const char *k) { return umr::array_tensor(a.at(k)).to(d); };
  umr::Cache out;
  auto save = [&](const char *k, at::Tensor v) {
    out.emplace_back(k, umr::tensor_array(v));
  };
  save("quaternion", umr::soma_matrix_quaternion(get("rotations")));
  save("euler", umr::soma_matrix_euler(get("rotations")));
  save("normalize", umr::soma_quaternion_normalize(get("q")));
  save("conjugate", umr::soma_quaternion_conjugate(get("q")));
  save("multiply", umr::soma_quaternion_multiply(get("q"), get("p")));
  save("twist", umr::soma_quaternion_twist(get("q"), get("axis")));
  save("alignment",
       umr::soma_bind_alignment(get("bind"), get("starts"), get("ends")));
  for (int axis = 0; axis < 3; ++axis) {
    auto name = "axis" + std::to_string(axis);
    save(name.c_str(),
         umr::soma_axis_rotation(get("angles"), axis, get("signs")));
  }
  umr::save_cache(argv[3], out);
}
