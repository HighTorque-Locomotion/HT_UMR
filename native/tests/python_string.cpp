#include "umr/python_string.hpp"
#include "umr/value.hpp"

#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 2)
    return 2;
  auto out = umr::Value::object();
  for (auto &[key, a] : umr::load_cache(argv[1])) {
    auto result = umr::Value::object();
    result.set("npz", umr::Value::string(umr::array_metadata_string(a)));
    size_t count = 1;
    for (auto d : a.shape)
      count *= d;
    if (count)
      result.set("first",
                 umr::Value::string(umr::array_metadata_string(a, true)));
    auto names = umr::Value::array();
    for (auto &s : umr::array_item_strings(a))
      names.items.push_back(umr::Value::string(s));
    result.set("items", names);
    if (a.dtype[1] != 'O') {
      auto scalars = umr::Value::array();
      for (size_t i = 0; i < count; ++i) {
        auto one = a;
        size_t index = i;
        ptrdiff_t offset = 0;
        for (size_t axis = a.shape.size(); axis-- > 0;) {
          offset += (index % a.shape[axis]) * a.strides[axis];
          index /= a.shape[axis];
        }
        one.data += offset;
        one.shape.clear();
        one.strides.clear();
        one.nbytes = a.itemsize;
        scalars.items.push_back(
            umr::Value::string(umr::array_metadata_string(one, true)));
      }
      result.set("numpy_scalars", scalars);
    }
    out.set(key, result);
  }
  std::cout << out.json() << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
