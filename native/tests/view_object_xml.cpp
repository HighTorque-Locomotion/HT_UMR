#include "umr/value.hpp"
#include "umr/view_scene.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 7)
    return 2;
  auto result =
      umr::view_object_xml_fragments(argv[1], std::stoi(argv[2]), argv[3],
                                     std::stod(argv[4]), std::stod(argv[5]));
  auto v = umr::Value::object();
  v.set("asset_xml", umr::Value::string(result.asset_xml));
  v.set("body_xml", umr::Value::string(result.body_xml));
  v.set("freejoint_name", umr::Value::string(result.freejoint_name));
  v.set("prefix", umr::Value::string(result.prefix));
  std::ofstream out(argv[6]);
  out << v.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
