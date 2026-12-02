#include "umr/body_runtime.hpp"
#include <ATen/Parallel.h>
int main(int argc, char **argv) {
  if (argc != 6 && argc != 7)
    return 2;
  at::set_num_threads(1);
  auto motion = umr::load_smpl_motion(argv[1]);
  umr::BodyBatchOptions options;
  options.device = argv[4];
  options.requested_batch_size = std::stoi(argv[5]);
  options.batch_size = 4;
  options.max_batch_size = argc == 7 ? std::stoi(argv[6]) : 7;
  umr::BodyRuntime runtime;
  auto ids = umr::slice_frames(motion.pose.size(0), 0, -1, 1, 0);
  auto output = runtime.motion(argv[2], motion, ids, options);
  umr::save_cache(argv[3], {{"vertices", umr::tensor_array(output.vertices)},
                            {"joints", umr::tensor_array(output.joints)}});
}
