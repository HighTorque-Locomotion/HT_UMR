#include "umr/viser_network.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc < 3)
    return 2;
  std::cout << umr::viser_network_rows(argv[1], std::stoi(argv[2]),
                                       argc > 3 ? umr::Value::string(argv[3])
                                                : umr::Value{})
                   .json()
            << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
