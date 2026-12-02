#include "umr/view_viser.hpp"
#include "umr/view_workflow.hpp"
#include <iostream>
int main(int argc, char **argv) try {
  if (argc < 4)
    return 2;
  auto fields = umr::load_cache(argv[2]);
  umr::Array q;
  umr::Cache overlays;
  for (auto &[key, a] : fields)
    if (key == "qpos")
      q = a;
    else
      overlays.emplace_back(key, a);
  std::vector<std::string> flags{"--paused", "--viser-host", "127.0.0.1",
                                 "--viser-port", "0"};
  for (int i = 4; i < argc; ++i)
    flags.push_back(argv[i]);
  auto options = umr::parse_view_arguments(flags, argv[3]);
  umr::run_viser_viewer(argv[1], q, options, overlays, 30., argv[3]);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
