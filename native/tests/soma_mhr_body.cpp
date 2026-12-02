#include "umr/soma_mhr_body.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 9)
    return 2;
  at::set_num_threads(1);
  at::Device d(argv[3]);
  umr::SomaMhrBody model(argv[1], argv[2], d, argv[4], argv[5], argv[6]);
  auto raw = umr::load_cache(argv[7]);
  std::map<std::string, umr::Array> a(raw.begin(), raw.end());
  auto get = [&](const char *k) { return umr::array_tensor(a.at(k)).to(d); };
  if (a.contains("oracle_rest"))
    model.prepare_rest(get("oracle_rest"), get("oracle_fitted"));
  else
    model.prepare(get("identity"), get("scale"), get("flex"));
  umr::Cache out;
  auto save = [&](std::string k, at::Tensor v) {
    out.emplace_back(k, umr::tensor_array(v));
  };
  save("public_weights", model.public_weights());
  save("rest_shape", model.rest_shape());
  save("fitted", model.fitted_bind());
  save("cached_bind", model.cached_bind());
  for (bool absolute : {false, true}) {
    auto result = model.pose(get("poses"), get("translation"), absolute);
    auto suffix = std::to_string(absolute);
    save("vertices" + suffix, result.vertices);
    save("joints" + suffix, result.joints);
    save("transforms" + suffix, result.transforms);
  }
  umr::save_cache(argv[8], out);
}
