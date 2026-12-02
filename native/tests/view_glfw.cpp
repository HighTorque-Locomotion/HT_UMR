#include "umr/view_glfw.hpp"
#include "umr/view_workflow.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc < 4)
    return 2;
  auto fields = umr::load_cache(argv[2]);
  umr::Array q;
  for (auto &[k, a] : fields)
    if (k == "qpos")
      q = a;
  auto options = umr::parse_view_arguments({argv + 4, argv + argc}, argv[3]);
  umr::run_glfw_viewer(argv[1], q, options, {}, 30., argv[3]);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
