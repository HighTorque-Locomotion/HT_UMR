#pragma once
#include "umr/mesh_binding.hpp"
#include "umr/object_source.hpp"
namespace umr {
struct CompositeRacket {
  std::vector<int32_t> slot_ids, face_ids, frame_ids;
  std::vector<Float3> bary, template_triangles, motion_triangles;
  std::filesystem::path source_tpose, tpose, trajectory;
};
struct CompositeRacketInputs {
  std::vector<Float3> slots;
  std::filesystem::path source_tpose, tpose, trajectory;
  int nearest_k = 24;
  std::shared_ptr<CompositeRacket> state;
};
CompositeRacket bind_composite_racket(
    const std::vector<Float3> &slots, const std::vector<Float3> &body_vertices,
    const std::vector<Face> &body_faces, std::vector<Float3> &source,
    std::vector<Float3> &normals, std::vector<int> &parts,
    std::vector<Float3> &tpose_normals, const std::vector<int32_t> &frames,
    const std::string &up, double ground, double scale,
    const std::filesystem::path &source_tpose,
    const std::filesystem::path &tpose, const std::filesystem::path &trajectory,
    int nearest_k = 24, int racket_part = 20);
void transport_composite_normals(std::vector<Float3> &targets,
                                 const std::vector<Float3> &robot_normals,
                                 const CompositeRacket &);
ObjectSource composite_racket_contacts(const std::vector<Float3> &source,
                                       size_t slots,
                                       const std::vector<int32_t> &racket_slots,
                                       const CompositeRacket &, double snap);
} // namespace umr
