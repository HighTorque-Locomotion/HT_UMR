#include "umr/arguments.hpp"
#include "umr/source_setup.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  at::set_num_threads(1);
  auto args = umr::parse_retarget_arguments(
      {"--config", argv[2], "--slots", argv[3], "--stream-chunk-frames", "300"},
      argv[1]);
  args.set("native_full_source", umr::Value::logical(false));
  auto setup = umr::prepare_smpl_source(args, argv[1]);
  umr::BodyRuntime runtime;
  auto arrays = umr::build_smpl_batch_features(
      runtime, args.find("smplx_model_dir")->text, setup.motion, setup.frames,
      setup.reference, setup.faces, setup.binding, setup.parts, setup.selected,
      setup.options);
  umr::save_result_npz(argv[4], arrays, true);
  umr::build_smpl_source_features(
      argv[5], runtime, args.find("smplx_model_dir")->text, setup.motion,
      setup.frames, setup.reference, setup.faces, setup.binding, setup.parts,
      setup.selected, setup.options);
}
