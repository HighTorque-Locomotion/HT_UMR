#pragma once
#include <ATen/ATen.h>
namespace umr {
class SomaTetraTransfer {
  at::Tensor faces_, face_ids_, bary_, tet_faces_;

public:
  SomaTetraTransfer(at::Tensor vertices, at::Tensor faces, at::Tensor target);
  at::Tensor forward(at::Tensor deformed) const;
  at::Tensor face_ids() const { return face_ids_; }
  at::Tensor bary() const { return bary_; }
  at::Tensor tet_faces() const { return tet_faces_; }
};
} // namespace umr
