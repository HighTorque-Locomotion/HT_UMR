#include "umr/motion.hpp"
#include "umr/value.hpp"
#include <ATen/Parallel.h>
#include <fstream>
#include <iostream>
int run(int argc, char **argv) {
  if (argc != 5 && argc != 7)
    return 2;
  at::set_num_threads(1);
  auto chosen =
      argc == 7 ? umr::select_smpl_motion(argv[1], argv[5], std::stoll(argv[6]))
                : std::pair<std::string, umr::SmplMotion>{
                      "", umr::load_smpl_motion(argv[1])};
  auto &motion = chosen.second;
  umr::Cache out{{"pose_aa", umr::tensor_array(motion.pose)},
                 {"trans_orig", umr::tensor_array(motion.translation)},
                 {"beta", umr::tensor_array(motion.betas)}};
  if (argc == 7) out.emplace_back("source_sequence_key", umr::motion_sequence_key(motion, chosen.first));
  if (std::string(argv[2]) != "-") {
    umr::SmplxModel model(argv[2], at::Device(argv[4]));
    auto result = umr::smpl_motion_batch(
        model, motion, {0, 2, static_cast<int32_t>(motion.pose.size(0) - 1)});
    out.emplace_back("vertices", umr::tensor_array(result.vertices));
    out.emplace_back("joints", umr::tensor_array(result.joints));
  }
  umr::save_cache(argv[3], out);
  auto meta = umr::Value::object();
  if (argc == 7)
    meta.set("sequence_key", umr::Value::string(chosen.first));
  meta.set("num_frames", umr::Value::integer(std::to_string(umr::motion_frame_count(motion))));
  meta.set("gender", umr::Value::string(motion.gender));
  meta.set("fps", umr::Value::floating(motion.fps));
  meta.set("output_up", umr::Value::string(motion.output_up));
  meta.set("human_scale", umr::Value::floating(motion.human_scale));
  meta.set("human_scale_mode", umr::Value::string(motion.scale_mode));
  meta.set("source_format", umr::Value::string(motion.source_format));
  meta.set("source_file", umr::Value::string(motion.source_file));
  std::ofstream(std::string(argv[3]) + ".json") << meta.json();
  return 0;
}
int main(int argc, char **argv) {
  try { return run(argc, argv); }
  catch (const umr::Error &error) {
    std::cerr << error.category << ": " << error.what() << "\n";
    return 1;
  }
  catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}
