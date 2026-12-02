#include "umr/lafan.hpp"
#include <ATen/Parallel.h>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 5)
    return 2;
  at::set_num_threads(1);
  umr::convert_lafan(argv[1], argv[2], argv[3], argv[4]);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
