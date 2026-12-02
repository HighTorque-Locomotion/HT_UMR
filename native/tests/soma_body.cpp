#include "umr/soma_body.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  try {
    auto body = umr::load_soma_bind_template(argv[1], argv[2]);
    umr::save_result_npz(argv[3], body.arrays, false);
    std::ofstream(argv[4]) << body.metadata.json();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
