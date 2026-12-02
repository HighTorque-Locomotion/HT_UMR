#include "umr/view_objects.hpp"
#include "umr/smplx.hpp"
#include "umr/value.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 5)
    return 2;
  std::ifstream in(argv[2]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto o = umr::parse_json(text);
  auto number = [&](const char *key) {
    auto p = o.find(key);
    return p->kind == umr::Value::Kind::Float ? p->real : std::stod(p->text);
  };
  umr::ObjectMotionOptions options;
  options.output_up = o.find("output_up")->text;
  options.convert_y_up = o.find("convert_y_up")->truth();
  options.ground_align = o.find("ground_align")->truth();
  options.floor_y = number("floor_y");
  options.ground_offset = number("ground_offset");
  options.scale = number("scale");
  std::array<float, 3> offset{};
  for (int i = 0; i < 3; ++i) {
    auto v = o.find("offset")->items[i];
    offset[i] = v.kind == umr::Value::Kind::Float ? v.real : std::stod(v.text);
  }
  auto a = umr::array_tensor(umr::read_npy(argv[3])).to(at::kInt).contiguous();
  std::vector<int32_t> ids(a.data_ptr<int32_t>(),
                           a.data_ptr<int32_t>() + a.numel());
  auto result = umr::read_view_object_motion(argv[1], ids, options, offset);
  umr::save_result_npz(argv[4], result, false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
