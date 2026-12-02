#pragma once
#include "umr/object_motion.hpp"
#include "umr/value.hpp"
#include "umr/view_scene.hpp"
#include <array>
namespace umr {
Cache read_view_object_motion(const std::filesystem::path &,
                              const std::vector<int32_t> &,
                              const ObjectMotionOptions &,
                              const std::array<float, 3> &offset);
Cache convert_view_obj_mesh(const std::filesystem::path &,
                            const std::filesystem::path &,
                            const std::string &output_up, bool convert_y_up,
                            double scale);
struct PreparedViewObject {
  ViewObjectXml xml;
  Cache motion;
};
std::vector<PreparedViewObject>
prepare_view_objects(const Cache &, const Value &, const std::vector<int32_t> &,
                     const std::filesystem::path &,
                     const std::filesystem::path &temp_dir);
} // namespace umr
