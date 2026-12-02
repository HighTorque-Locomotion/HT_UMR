#include "umr/object_source.hpp"
#include "umr/smplx.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "--empty-template") {
    umr::ObjectSource empty;
    empty.metadata = umr::Value::object();
    empty.metadata.set("prop_path", umr::Value::string(argv[2]));
    empty.arrays = {{"source_points_local",
                     umr::tensor_array(at::zeros({0, 3}, at::kFloat))},
                    {"retarget_points_local",
                     umr::tensor_array(at::zeros({0, 3}, at::kFloat))}};
    auto args = umr::Value::object();
    args.set("config_data", umr::Value::object());
    try {
      umr::object_source_from_template(args, empty, {0}, {{0, 0, 0}}, 1, 1.);
    } catch (const umr::Error &e) {
      return e.category == "IndexError" ? 0 : 4;
    }
    return 5;
  }
  if (argc != 5)
    return 2;
  try {
    std::ifstream f(argv[1]);
    std::string s{std::istreambuf_iterator<char>(f), {}};
    auto args = umr::parse_json(s);
    auto raw = umr::load_cache(argv[2]);
    std::map<std::string, umr::Array> a(raw.begin(), raw.end());
    auto ft = umr::array_tensor(a.at("frames")),
         st = umr::array_tensor(a.at("source"));
    std::vector<int32_t> frames(ft.data_ptr<int>(),
                                ft.data_ptr<int>() + ft.numel());
    std::vector<std::array<float, 3>> source(st.numel() / 3);
    std::memcpy(source.data(), st.data_ptr<float>(), st.numel() * 4);
    auto result = umr::load_object_source(args, argv[3], frames, source,
                                          st.size(1), .789123);
    if (!result)
      return 3;
    umr::save_cache(argv[4], result->arrays);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
