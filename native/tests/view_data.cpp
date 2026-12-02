#include "umr/view_data.hpp"
#include "umr/smplx.hpp"
#include <ATen/Parallel.h>
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 5)
    return 2;
  at::set_num_threads(1);
  auto fields = umr::load_cache(argv[1]);
  std::ifstream in(argv[2]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto options = umr::parse_json(text);
  auto frames = umr::read_npy(argv[3]);
  auto out = umr::prepare_view_overlays(fields, options, frames);
  for (auto &[name, array] : fields)
    if (name == "qpos") {
      auto camera = umr::prepare_view_camera(array, options);
      out.insert(out.end(), camera.begin(), camera.end());
      auto q = umr::array_tensor(array).to(at::kDouble).contiguous();
      auto look = umr::array_tensor(camera[0].second),
           dist = umr::array_tensor(camera[1].second);
      std::array<double, 3> fixed;
      std::copy_n(look.data_ptr<double>(), 3, fixed.begin());
      umr::ViewCameraState state;
      state.lookat = fixed;
      state.distance = dist.item<double>();
      state.azimuth = options.find("camera_azimuth")->real;
      state.elevation = options.find("camera_elevation")->real;
      auto poses = at::empty({q.size(0), 6}, at::kDouble);
      for (int64_t i = 0; i < q.size(0); ++i) {
        std::array<double, 3> center;
        std::copy_n(q.data_ptr<double>() + i * q.size(1), 3, center.begin());
        umr::update_view_camera(state, options, center, fixed,
                                dist.item<double>(), i);
        auto *p = poses.data_ptr<double>() + i * 6;
        std::copy(state.lookat.begin(), state.lookat.end(), p);
        p[3] = state.distance;
        p[4] = state.azimuth;
        p[5] = state.elevation;
      }
      out.emplace_back("camera.poses", umr::tensor_array(poses));
    }
  for (auto &[name, array] : fields)
    if (name == "source_ground_contact_distances") {
      out.emplace_back("ground.colors",
                       umr::tensor_array(umr::view_ground_colors(
                           umr::array_tensor(array), .075, 1.)));
    }
  umr::save_cache(argv[4], out);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
