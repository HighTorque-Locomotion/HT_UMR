#pragma once
#include "umr/character.hpp"
#include "umr/robot_mesh.hpp"
#include "umr/source_surface.hpp"
namespace umr {
struct CharacterSurface {
  std::vector<Float3> vertices, native_vertices, body_vertices;
  std::vector<Face> faces;
  std::vector<int> geom_ids, body_ids, parts;
  std::vector<std::string> body_names, vertex_names;
  std::vector<std::array<float, 9>> body_to_native;
  std::string center_label;
};
struct CharacterBinding {
  MeshBinding projection;
  std::vector<int> body_ids, parts;
  std::vector<std::string> names;
  std::vector<Float3> positions, normals, tpose_normals;
  std::vector<std::array<float, 9>> body_to_native;
};
CharacterSurface character_surface(const std::filesystem::path &,
                                   const std::string &, const std::string &,
                                   bool);
CharacterBinding bind_character(const CharacterSurface &,
                                const std::vector<Float3> &, int, bool);
SourceSurface character_world_slots(const CharacterBinding &,
                                    const CharacterTransforms &, bool);
std::vector<Float3> character_normal_targets(const CharacterBinding &,
                                             const CharacterTransforms &,
                                             const std::vector<Float3> &, bool);
int character_segment_id(std::string);
Cache character_surface_arrays(const CharacterSurface &);
Cache character_binding_arrays(const CharacterBinding &);
} // namespace umr
