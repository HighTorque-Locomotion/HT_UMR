#include "umr/hsi_result.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  std::ifstream f(argv[2]);
  auto config =
      umr::parse_json(std::string(std::istreambuf_iterator<char>(f), {}));
  if (std::string(argv[6]) == "patch")
    umr::patch_hsi_result(argv[1], config, argv[3], argv[4]);
  std::cout << (umr::hsi_result_compatible(argv[1], config, argv[5], argv[3],
                                           argv[4])
                    ? "true"
                    : "false")
            << "\n";
}
