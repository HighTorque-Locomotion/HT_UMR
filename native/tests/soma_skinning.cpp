#include "umr/soma_skinning.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  at::set_num_threads(1);
  at::Device d(argv[1]);
  auto raw = umr::load_cache(argv[2]);
  std::map<std::string, umr::Array> a(raw.begin(), raw.end());
  auto get = [&](const char *k) { return umr::array_tensor(a.at(k)).to(d); };
  auto p = umr::array_tensor(a.at("parents")).to(at::kLong).contiguous();
  std::vector<int64_t> parents(p.data_ptr<int64_t>(),
                               p.data_ptr<int64_t>() + p.numel());
  umr::SomaSkinning model(parents, get("weights"), get("bind"), get("shape"),
                          get("orient"));
  umr::Cache out;
  auto save = [&](std::string k, at::Tensor v) {
    out.emplace_back(k, umr::tensor_array(v));
  };
  save("inverse", model.inverse());
  save("local_rotations", model.local_rotations());
  save("local_translations", model.local_translations());
  for (bool absolute : {false, true})
    for (bool align : {false, true}) {
      auto world = model.fk(get("rotations"), get("translation"),
                            align ? get("align") : at::Tensor{}, absolute);
      std::string key = std::to_string(absolute) + std::to_string(align);
      save("world" + key, world);
      save("vertices" + key, model.skin(world));
    }
  umr::save_cache(argv[3], out);
}
