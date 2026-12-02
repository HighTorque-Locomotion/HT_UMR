#include "umr/soma_reader.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  try {
    auto result = std::string(argv[1]) == "usd"
                      ? umr::read_soma_usd(argv[2])
                      : umr::read_soma_bvh(argv[2], argv[3]);
    umr::save_result_npz(argv[4], result.arrays, false);
    std::ofstream(argv[5]) << result.metadata.json();
  } catch (const umr::Error &e) {
    std::cerr << e.category << ": " << e.what() << '\n';
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
