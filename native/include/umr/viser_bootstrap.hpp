#pragma once
#include "umr/viser_camera.hpp"
namespace umr {
Value viser_bootstrap(const std::string &title, const std::string &run_id,
                      ViserPoint lookat, ViserPoint position);
} // namespace umr
