#include "umr/segments.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::ifstream input(argv[1]);
  std::string text{std::istreambuf_iterator<char>(input), {}};
  umr::BodySegments segments;
  segments.configure(umr::parse_json(text));
  auto out = umr::Value::object();
  for (auto &segment : segments.segments()) {
    auto value = umr::Value::object();
    value.set("sample_slots",
              umr::Value::integer(std::to_string(segment.samples)));
    value.set("point_cost", umr::Value::floating(segment.point_cost));
    value.set("normal_cost", umr::Value::floating(segment.normal_cost));
    out.set(segment.name, value);
  }
  std::cout << out.json() << "\n";
}
