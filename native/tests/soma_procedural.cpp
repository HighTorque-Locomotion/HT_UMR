#include "umr/soma_procedural.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
#include <fstream>
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  at::set_num_threads(1);
  at::Device device(argv[3]);
  std::ifstream f(argv[1]);
  std::string text{std::istreambuf_iterator<char>(f), {}};
  auto rig = umr::read_soma_template_rig(argv[2], "c_skin_mid");
  umr::SomaProcedural model(umr::parse_json(text), rig);
  auto raw = umr::load_cache(argv[4]);
  std::map<std::string, umr::Array> a(raw.begin(), raw.end());
  auto get = [&](const char *k) {
    auto value = umr::array_tensor(a.at(k));
    auto key = std::string(k) + "_strides";
    if (a.contains(key)) {
      auto strides = umr::array_tensor(a.at(key)).to(at::kLong).contiguous();
      std::vector<int64_t> layout(strides.data_ptr<int64_t>(),
                                  strides.data_ptr<int64_t>() +
                                      strides.numel());
      auto restored = at::empty_strided(value.sizes(), layout, value.options());
      restored.copy_(value);
      value = restored;
    }
    return value.to(device);
  };
  umr::Cache out;
  for (auto &[k, v] : model.buffers())
    out.emplace_back(k, umr::tensor_array(v));
  auto save = [&](const char *k, at::Tensor v) {
    out.emplace_back(k, umr::tensor_array(v));
  };
  save("oriented", model.orient(get("rotations")));
  save("translated", model.translations(get("target_world")));
  save("angles", model.twist_angles(get("rotations"), get("source_world")));
  save("twists", model.twist_rotations(get("rotations"), get("source_world")));
  save("expanded",
       model.expand(get("rotations"), get("source_world"),
                    get("target_rotations"), get("target_translations")));
  save("angles_implicit", model.twist_angles(get("rotations")));
  umr::save_cache(argv[5], out);
}
