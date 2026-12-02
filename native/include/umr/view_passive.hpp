#pragma once
#include "umr/view_render.hpp"
namespace umr {
void run_passive_viewer(const std::filesystem::path &, const Array &,
                        const Value &, const Cache &, double fps,
                        bool all_mode = false, double all_distance = 0.);
}
