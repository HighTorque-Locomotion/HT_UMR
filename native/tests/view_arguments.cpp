#include "umr/view_workflow.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  std::cout
      << umr::parse_view_arguments({argv + 1, argv + argc}, "/fixture").json()
      << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
