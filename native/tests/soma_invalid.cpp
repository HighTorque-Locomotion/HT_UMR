#include "umr/smplx.hpp"
#include "umr/soma_body.hpp"
#include <functional>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  try {
    auto sequence = umr::read_soma_bvh(argv[1], argv[2]);
    auto body = umr::load_soma_bind_template(argv[3]);
    int cases = 0;
    auto failure = [&](auto call) {
      bool failed = false;
      try {
        call();
      } catch (const std::exception &) {
        failed = true;
      }
      if (!failed)
        throw std::runtime_error("invalid body accepted");
      ++cases;
    };
    failure([&] { umr::soma_motion(sequence, body, {}); });
    auto missing = body;
    missing.metadata.find("joint_short_names")->items.pop_back();
    failure([&] { umr::soma_motion(sequence, missing, {0}); });
    for (auto key : {"skinning_weights", "bind_transforms", "points"}) {
      auto bad = body;
      for (auto &[name, a] : bad.arrays)
        if (name == key)
          a = umr::tensor_array(at::zeros({1, 2}, at::kFloat));
      failure([&] { umr::soma_motion(sequence, bad, {0}); });
    }
    auto bad = sequence;
    bad.metadata.find("joint_names")->items.clear();
    failure([&] { umr::soma_global_transforms(bad, {0}); });
    for (auto key :
         {"parents", "offsets", "channel_offsets", "motion_values"}) {
      auto broken = sequence;
      for (auto &[name, a] : broken.arrays)
        if (name == key)
          a = umr::tensor_array(at::zeros({1, 2}, at::kDouble));
      failure([&] { umr::soma_global_transforms(broken, {0}); });
    }
    std::cout << "{\"safe_failures\":" << cases << "}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
