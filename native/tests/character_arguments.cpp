#include "umr/character_arguments.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc < 2)
    return 2;
  std::cout
      << umr::parse_character_arguments({argv + 2, argv + argc}, argv[1]).json()
      << '\n';
} catch (const umr::Error &e) {
  auto report = umr::Value::object();
  report.set("error", umr::Value::string(e.category));
  report.set("message", umr::Value::string(e.what()));
  std::cerr << report.json() << '\n';
  return 1;
}
