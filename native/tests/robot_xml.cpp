#include "umr/robot_xml.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  std::ifstream f(argv[1]);
  std::string text{std::istreambuf_iterator<char>(f), {}};
  std::cout << umr::prepare_robot_xml(umr::parse_json(text), argv[2]).string()
            << '\n';
}
