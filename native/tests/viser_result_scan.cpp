#include "umr/viser_result_scan.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc == 3) {
    std::string mode = argv[1];
    if (mode == "prefix")
      std::cout
          << umr::Value::string(umr::viser_recording_prefix(argv[2])).json()
          << '\n';
    else if (mode == "resolve")
      std::cout << umr::Value::string(
                       umr::resolve_viser_result_directory(argv[2]).string())
                       .json()
                << '\n';
    else
      return 2;
    return 0;
  }
  if (argc != 2)
    return 2;
  auto paths = umr::scan_viser_result_files(argv[1]);
  auto result = umr::Value::object(), values = umr::Value::array();
  for (auto &p : paths)
    values.items.push_back(umr::Value::string(p.string()));
  result.set("paths", values);
  result.set("labels", umr::viser_result_labels(argv[1], paths));
  std::cout << result.json() << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
