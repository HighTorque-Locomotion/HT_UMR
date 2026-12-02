#include "umr/hsi_motion.hpp"
#include "umr/hsi_source.hpp"
#include "umr/value.hpp"
#include <ATen/Parallel.h>
#include <fstream>
int main(int argc, char **argv) {
  if (argc == 4) {
    umr::save_result_npz(argv[2], umr::hsi_standard_motion(argv[3], argv[1]),
                         true);
    return 0;
  }
  if (argc != 3)
    return 2;
  at::set_num_threads(1);
  auto m = umr::load_hsi_motion(argv[1]);
  umr::save_cache(argv[2], {{"poses", umr::tensor_array(m.pose)},
                            {"trans", umr::tensor_array(m.translation)},
                            {"betas", umr::tensor_array(m.betas)}});
  auto meta = umr::Value::object();
  meta.set("gender", umr::Value::string(m.gender));
  meta.set("model_type", umr::Value::string(m.model_type));
  meta.set("fps", umr::Value::floating(m.fps));
  meta.set("output_up", umr::Value::string(m.output_up));
  meta.set("human_scale", umr::Value::floating(m.human_scale));
  meta.set("human_scale_mode", umr::Value::string(m.scale_mode));
  std::ofstream(std::string(argv[2]) + ".json") << meta.json();
}
