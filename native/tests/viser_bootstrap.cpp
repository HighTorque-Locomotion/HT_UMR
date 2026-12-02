#include "umr/viser_bootstrap.hpp"
#include <fstream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::ofstream out(argv[1]);
  out << umr::viser_bootstrap("UMR bootstrap test", "TEST_RUN", {.1, .2, .3},
                              {3, 4, 5})
             .json();
}
