#include "umr/viser_capsule.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  umr::save_result_npz(
      argv[3], umr::make_viser_capsule(std::stod(argv[1]), std::stod(argv[2])),
      false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
