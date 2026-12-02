#include "umr/arguments.hpp"
#include "umr/local_regions.hpp"
#include "umr/robot_xml.hpp"
#include "umr/source_setup.hpp"
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  auto args = umr::parse_retarget_arguments(
      {"--config", argv[2], "--slots",
       (std::filesystem::path(argv[3]) / "constrained_slots.npz").string()},
      argv[1]);
  args.set("local_region_prepared", umr::Value::string(argv[3]));
  args.set("native_full_source", umr::Value::logical(true));
  auto setup = umr::prepare_smpl_source(args, argv[1]);
  auto xml = umr::prepare_robot_xml(args, argv[1]);
  char error[4096];
  auto *m = mj_loadXML(xml.c_str(), nullptr, error, sizeof(error));
  if (!m)
    throw std::runtime_error(error);
  auto &config = *args.find("config_data");
  auto slots =
      umr::bind_robot_slots(m, config, setup.robot_slots.points, "smplx");
  umr::apply_local_regions(
      m, config, "smplx", slots,
      umr::load_local_regions(std::filesystem::path(argv[3]) / "regions.npz"));
  auto reference = umr::robot_reference_normals(m, config, slots, "smplx");
  umr::BodyRuntime runtime;
  auto features = umr::build_smpl_full_features(
      runtime, args.find("smplx_model_dir")->text, setup.motion, setup.frames,
      setup.reference, setup.faces, setup.binding, setup.parts, setup.selected,
      reference, setup.options);
  auto t = at::from_blob(reference.data(), {int64_t(reference.size()), 3},
                         at::kFloat)
               .clone();
  features.emplace_back("reference_normals", umr::tensor_array(t));
  umr::save_cache(argv[4], features);
  mj_deleteModel(m);
}
