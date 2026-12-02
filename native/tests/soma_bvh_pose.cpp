#include "umr/soma_kinematics.hpp"
#include <fstream>
#include <numeric>
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  auto raw = umr::read_soma_bvh(argv[1], {});
  std::ifstream f(argv[2]);
  std::string text{std::istreambuf_iterator<char>(f), {}};
  auto names = umr::parse_json(text);
  std::vector<std::string> public_names;
  for (auto &v : names.items)
    public_names.push_back(v.text);
  std::vector<int32_t> frames(
      std::stoll(raw.metadata.find("num_frames")->text));
  std::iota(frames.begin(), frames.end(), 0);
  umr::save_cache(argv[4], umr::soma_bvh_pose(raw, frames, public_names,
                                              std::stoi(argv[3])));
}
