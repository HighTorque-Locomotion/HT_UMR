#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <iostream>
int main() {
  try {
    at::set_num_threads(1);
    auto options = at::TensorOptions().dtype(at::kDouble).device(at::kCPU);
    auto x = at::arange(6, options).reshape({2, 3});
    auto expected = at::tensor({5., 14., 14., 50.}, options).reshape({2, 2});
    auto cpu = at::mm(x, x.t());
    if (!at::equal(cpu, expected))
      return 2;
    if (!at::globalContext().hasCUDA()) {
      std::cerr << "CUDA unavailable\n";
      return 3;
    }
    auto gpu_x = x.to(at::kCUDA);
    auto gpu = at::mm(gpu_x, gpu_x.t()).to(at::kCPU);
    if (!at::equal(gpu, expected))
      return 4;
    std::cout << "ATen CPU/CUDA native matrix probe passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 5;
  }
}
