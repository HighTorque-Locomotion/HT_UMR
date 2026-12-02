#pragma once
#include "umr/smplx.hpp"
namespace umr {
struct CharacterMotion {
  at::Tensor frames;
  double fps = 30;
  int64_t loop_mode = 0;
  std::filesystem::path source;
};
struct CharacterJoint {
  int parent = -1, dimension = 0, offset = 0;
  std::string name;
  std::array<float, 3> axis{}, translation{};
  std::array<float, 4> rotation{0, 0, 0, 1};
};
struct CharacterSkeleton {
  std::vector<CharacterJoint> joints;
  int dofs = 0;
};
struct CharacterTransforms {
  std::vector<std::string> names;
  at::Tensor positions, rotations;
};
CharacterMotion read_character_motion(const std::filesystem::path &);
std::vector<std::pair<std::string, CharacterMotion>>
read_character_collection(const std::filesystem::path &,
                          const std::filesystem::path &root);
CharacterSkeleton read_character_skeleton(const std::filesystem::path &);
CharacterTransforms character_transforms(const CharacterSkeleton &, at::Tensor);
at::Tensor character_quat_matrix(at::Tensor);
} // namespace umr
