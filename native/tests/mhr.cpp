#include "umr/mhr.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
#include <fstream>
#include <torch/csrc/jit/runtime/graph_executor.h>
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  at::set_num_threads(1);
  if (std::getenv("UMR_MHR_DIAGNOSTIC_DETERMINISTIC"))
    at::globalContext().setDeterministicAlgorithms(true, false);
  umr::MhrModel model(argv[1], at::Device(argv[2]));
  auto arrays = umr::load_cache(argv[3]);
  std::map<std::string, umr::Array> a(arrays.begin(), arrays.end());
  auto result = model.forward(umr::array_tensor(a.at("identity")),
                              umr::array_tensor(a.at("scale")),
                              umr::array_tensor(a.at("flex")));
  umr::Cache out;
  for (size_t i = 0; i < result.size(); ++i)
    out.emplace_back(std::to_string(i), umr::tensor_array(result[i]));
  umr::save_cache(argv[4], out);
  if (std::getenv("UMR_DUMP_JIT_GRAPH"))
    std::ofstream(std::string(argv[4]) + ".graph")
        << *torch::jit::lastExecutedOptimizedGraph();
}
