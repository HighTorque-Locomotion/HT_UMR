#include "umr/smplx.hpp"
#include "umr/training_data.hpp"
#include <ATen/CPUGeneratorImpl.h>
#include <torch/utils.h>
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  torch::manual_seed(std::stoull(argv[1]));
  (void)at::rand({17});
  int64_t n = std::stoll(argv[2]), period = std::stoll(argv[3]);
  std::vector<at::Tensor> orders;
  auto rates = at::empty({period * 2 + 3}, at::kDouble);
  double current = .001;
  for (int64_t i = 0; i < rates.numel(); ++i) {
    orders.push_back(umr::training_epoch_order(n));
    current = umr::cosine_learning_rate(current, .001, 1e-5, period, i);
    rates.data_ptr<double>()[i] = current;
  }
  auto state = at::detail::getDefaultCPUGenerator().get_state().to(at::kInt);
  umr::save_cache(argv[4], {{"orders", umr::tensor_array(at::stack(orders))},
                            {"rates", umr::tensor_array(rates)},
                            {"state", umr::tensor_array(state)}});
}
