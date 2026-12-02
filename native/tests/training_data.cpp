#include "umr/training_data.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
#include <map>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  at::set_num_threads(1);
  auto arrays = umr::load_cache(argv[1]);
  auto target = umr::array_tensor(arrays.at(0).second);
  umr::LegacyRandom numpy(std::stoull(argv[3])),
      python(std::stoull(argv[3]), true);
  umr::AugmentationOptions options{std::stod(argv[4]), std::stod(argv[5]),
                                   bool(std::stoi(argv[6]))};
  std::vector<at::Tensor> results;
  for (int i : {0, 2, 1, 0, 1, 2})
    results.push_back(
        umr::augment_correspondence(target[i], numpy, python, options));
  auto post = at::empty({9}, at::kDouble);
  auto *p = post.data_ptr<double>();
  for (int i = 0; i < 3; ++i)
    p[i] = numpy.uniform();
  for (int i = 0; i < 3; ++i)
    p[3 + i] = numpy.normal();
  for (int i = 0; i < 3; ++i)
    p[6 + i] = python.uniform();
  umr::save_cache(argv[2], {{"source", umr::tensor_array(at::stack(results))},
                            {"post", umr::tensor_array(post)}});
}
