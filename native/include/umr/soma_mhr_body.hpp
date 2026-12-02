#pragma once
#include "umr/mhr_identity.hpp"
#include "umr/soma_procedural.hpp"
#include "umr/soma_skeleton.hpp"
#include "umr/soma_skinning.hpp"
namespace umr {
struct SomaMhrOutput {
  at::Tensor vertices, joints, transforms;
};
class SomaMhrBody {
public:
  SomaMhrBody(const std::filesystem::path &assets, const std::string &lod,
              at::Device device, const std::filesystem::path &warp_bundle,
              const std::filesystem::path &warp_sources,
              const std::filesystem::path &warp_cache);
  void prepare(at::Tensor identity, at::Tensor scale, at::Tensor flex = {});
  // Diagnostic entry: same original prepare_identity remainder, with an oracle
  // rest shape to isolate upstream CUDA atomic reductions in component tests.
  void prepare_rest(at::Tensor rest, at::Tensor fitted_public = {});
  SomaMhrOutput pose(at::Tensor poses, at::Tensor translation, bool absolute);
  at::Tensor public_weights() const { return public_skin_->weights(); }
  at::Tensor rest_shape() const { return rest_; }
  at::Tensor fitted_bind() const { return fitted_; }
  at::Tensor cached_bind() const { return cached_; }

private:
  std::unique_ptr<WarpAlignment> warp_;
  std::unique_ptr<MhrIdentity> identity_;
  std::unique_ptr<SomaTetraTransfer> identity_lod_transfer_;
  std::unique_ptr<SomaProcedural> procedural_;
  std::unique_ptr<SomaSkeletonTransfer> skeleton_;
  std::unique_ptr<SomaSkinning> skin_, public_skin_, source_fk_;
  at::Tensor bind_, bind_local_, control_, rest_, fitted_, cached_;
  at::Tensor expand_bind(at::Tensor public_bind) const;
};
} // namespace umr
