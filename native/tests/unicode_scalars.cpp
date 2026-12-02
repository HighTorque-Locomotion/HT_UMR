#include "umr/unicode.hpp"
#include "umr/value.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 2)
    return 2;
  auto out = umr::Value::object();
  for (auto &[k, a] : umr::load_cache(argv[1]))
    out.set(k, umr::Value::string(umr::unicode_scalar_text(a)));
  std::cout << out.json() << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
