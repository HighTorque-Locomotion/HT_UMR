#include "umr/grail_usd.hpp"
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  umr::export_grail_usd_obj(
      argv[1], argv[2], {},
      {std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5])});
}
