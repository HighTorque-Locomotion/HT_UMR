#include "umr/soma_rig.hpp"
#include "umr/value.hpp"
#include <ATen/Parallel.h>
#include <fstream>
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  at::set_num_threads(1);
  auto raw = umr::read_soma_template_rig(argv[1], argv[2]);
  std::ifstream f(argv[3]);
  std::string s{std::istreambuf_iterator<char>(f), {}};
  auto def = umr::parse_json(s);
  std::vector<std::string> names;
  for (auto &n :
       def.find("public_rig_derivation")->find("main_joint_names")->items)
    names.push_back(n.text);
  umr::save_cache(argv[4], raw);
  umr::save_cache(argv[5], umr::soma_public_rig(raw, names));
}
