#pragma once
#include <filesystem>
#include <string>
#include <vector>
namespace umr {
std::filesystem::path resolve_view_robot_xml(const std::filesystem::path &,
                                             const std::filesystem::path &root);
std::filesystem::path
resolve_view_source_directory(const std::vector<std::filesystem::path> &,
                              const std::filesystem::path &root);
std::string normalize_view_scene_xml(const std::string &,
                                     const std::filesystem::path &xml_path,
                                     const std::filesystem::path &root,
                                     bool insert_objects = false,
                                     bool normalize_scene = true);
std::string all_view_scene_xml(
    const std::vector<std::pair<std::string, std::filesystem::path>> &,
    const std::filesystem::path &root);
struct ViewObjectXml {
  std::string asset_xml, body_xml, freejoint_name, prefix;
};
ViewObjectXml view_object_xml_fragments(const std::filesystem::path &,
                                        int object_id, const std::string &role,
                                        double alpha, double mesh_scale);
ViewObjectXml view_obj_geometry_fragment(const std::filesystem::path &,
                                         const std::string &prefix, int mesh_id,
                                         double alpha);
std::string insert_view_object_xml(const std::string &, const ViewObjectXml &);
} // namespace umr
