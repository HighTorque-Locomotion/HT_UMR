#include "umr/batch.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  std::ifstream f(argv[3]);
  std::ostringstream text;
  text << f.rdbuf();
  auto input = umr::parse_json(text.str());
  auto result = umr::boneseed_template_configs(*input.find("base"), argv[2],
                                               *input.find("batch"), argv[1]);
  std::cout << result.json() << '\n';
} catch (const umr::Error &e) {
  auto error = umr::Value::object();
  error.set("error", umr::Value::string(e.category));
  error.set("message", umr::Value::string(e.what()));
  std::cout << error.json() << '\n';
  return 1;
}
