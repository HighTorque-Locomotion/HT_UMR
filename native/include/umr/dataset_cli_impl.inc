// Included in correspondence_dataset.cpp to share the exact sampling helpers.
namespace {
Value dataset_schema(const std::filesystem::path &root) {
  auto data = parse_json(
#include "umr/dataset_argument_schema.inc"
  );
  std::function<Value(Value)> expand = [&](Value v) -> Value {
    if (v.kind == Value::Kind::Object) {
      if (auto p = v.find("root_path"))
        return Value::string((root / p->text).string());
      for (auto &[k, x] : v.entries)
        x = expand(x);
    } else if (v.kind == Value::Kind::Array)
      for (auto &x : v.items)
        x = expand(x);
    return v;
  };
  return expand(data);
}
} // namespace
Value parse_dataset_arguments(const std::vector<std::string> &cli,
                              const std::filesystem::path &root) {
  return parse_schema_arguments(cli, dataset_schema(root));
}
void build_dataset_cli(const Value &args, const std::filesystem::path &root) {
  std::filesystem::path output = text(args, "out");
  if (!output.parent_path().empty())
    std::filesystem::create_directories(output.parent_path());
  auto constants = dataset_schema(root);
  SurfaceSamplingOptions options;
  options.points = num(args, "num_points", 4096);
  options.seed = num(args, "seed", 0);
  options.oversample = num(args, "surface_oversample_ratio", 8);
  options.curvature_weight = num(args, "surface_curvature_weight", 0.);
  options.curvature_power = num(args, "surface_curvature_power", 1.);
  auto seed = options.seed;
  auto center = text(args, "smpl_center", "spine1");
  double ratio = num(args, "bbox_center_ratio", .598916);
  std::vector<Sample> samples;
  auto config = Value::object();
  for (auto &[type, offset] : std::vector<std::pair<std::string, int>>{
           {"smpl", 500}, {"smplx", 1000}, {"smplh", 2000}}) {
    auto spec = Value::object();
    spec.set("type", Value::string(type));
    spec.set("dir", Value::string(std::filesystem::absolute(
                                      text(args, (type + "_dir").c_str()))
                                      .string()));
    std::vector<std::string> genders =
        type == "smpl" ? std::vector<std::string>{"neutral"}
                       : std::vector<std::string>{"neutral", "male", "female"};
    for (size_t i = 0; i < genders.size(); ++i) {
      options.seed = seed + offset + 100 * i;
      auto sample =
          human_sample(spec, genders[i], options, center, ratio, config, root);
      if (sample)
        samples.push_back(std::move(*sample));
    }
  }
  options.exterior = boolean(args.find("robot_exterior_surface"), true);
  options.occlusion_distance =
      num(args, "robot_exterior_occlusion_distance", .12);
  options.exterior_method = text(args, "robot_exterior_method", "first_hit");
  options.ray_distance = num(args, "robot_exterior_ray_distance", 0.);
  auto add_robot = [&](std::string name, std::filesystem::path xml,
                       std::string center, std::string pose, Value qpos,
                       Value mimic, int offset, Value reset = {}) {
    auto robot = Value::object();
    robot.set("name", Value::string(name));
    robot.set("to_smpl_frame", *args.find("g1_to_smpl_frame"));
    robot.set("mimic_qpos", mimic);
    robot.set("reset_key", reset);
    options.seed = seed + offset;
    samples.push_back(
        robot_sample(robot, qpos, pose, xml, center, options, root));
  };
  if (args.find("include_original_g1")->truth())
    add_robot("unitree_g1", text(args, "g1_xml"), "pelvis",
              text(args, "g1_pose"), *constants.find("g1_qpos"),
              *constants.find("g1_mimic"), 3000);
  if (args.find("include_g1_brainco_hand")->truth())
    add_robot("unitree_g1_brainco_hand", text(args, "g1_brainco_hand_xml"),
              "pelvis", text(args, "g1_pose"), *constants.find("g1_qpos"),
              *constants.find("g1_mimic"), 4000);
  if (args.find("include_pipluspro")->truth())
    add_robot("pipluspro", text(args, "pipluspro_xml"),
              text(args, "pipluspro_root_body"), text(args, "pipluspro_pose"),
              *constants.find("piplus_qpos"), Value::object(), 5000);
  auto &names = args.find("supported_robot_names")->items;
  auto &robots = *constants.find("robots");
  if (args.find("include_supported_robots")->truth())
    for (size_t i = 0; i < names.size(); ++i) {
      auto &s = *robots.find(names[i].text);
      auto *reset = s.find("reset_key");
      add_robot(text(s, "name"), text(s, "xml_path"), text(s, "root_body_name"),
                text(args, "supported_robot_pose"), *s.find("tpose_qpos"),
                Value::object(), 6000 + 100 * i, reset ? *reset : Value{});
    }
  if (samples.empty())
    throw Error("RuntimeError", "No samples were built.");
  Cache fields;
  std::vector<std::string> sample_names, centers;
  std::vector<at::Tensor> points, offsets;
  for (auto &s : samples) {
    sample_names.push_back(s.name);
    centers.push_back(s.center);
    points.push_back(s.points);
    offsets.push_back(s.offset);
  }
  auto add = [&](const std::string &k, at::Tensor v) {
    fields.emplace_back(k, tensor_array(v));
  };
  auto string = [&](const char *k) {
    fields.emplace_back(k, unicode_scalar(text(args, k)));
  };
  auto flag = [&](const char *k) {
    fields.emplace_back(
        k, make_array("|b1", {}, false, {std::byte(args.find(k)->truth())}));
  };
  auto integer = [&](const char *k) {
    add(k, at::scalar_tensor(int64_t(num(args, k, 0)), at::kInt));
  };
  auto real = [&](const char *k) {
    add(k, at::scalar_tensor(num(args, k, 0), at::kFloat));
  };
  fields.emplace_back("names", unicode_strings(sample_names));
  add("points", at::stack(points).to(at::kFloat));
  add("root_offsets", at::stack(offsets).to(at::kFloat));
  fields.emplace_back("center_modes", unicode_strings(centers));
  for (auto k : {"num_points", "seed", "surface_oversample_ratio"})
    integer(k);
  for (auto k : {"surface_curvature_weight", "surface_curvature_power",
                 "bbox_center_ratio"})
    real(k);
  string("g1_pose");
  flag("g1_to_smpl_frame");
  string("g1_xml");
  flag("include_original_g1");
  string("g1_brainco_hand_xml");
  flag("include_g1_brainco_hand");
  string("pipluspro_xml");
  flag("include_pipluspro");
  string("pipluspro_root_body");
  string("pipluspro_pose");
  flag("include_supported_robots");
  std::vector<std::string> selected, xmls, roots;
  for (auto &name : names) {
    auto &s = *robots.find(name.text);
    selected.push_back(name.text);
    xmls.push_back(text(s, "xml_path"));
    roots.push_back(text(s, "root_body_name"));
  }
  fields.emplace_back("supported_robot_names", unicode_strings(selected));
  fields.emplace_back("supported_robot_xmls", unicode_strings(xmls));
  fields.emplace_back("supported_robot_root_bodies", unicode_strings(roots));
  string("supported_robot_pose");
  flag("robot_exterior_surface");
  real("robot_exterior_occlusion_distance");
  string("robot_exterior_method");
  real("robot_exterior_ray_distance");
  for (size_t i = 0; i < samples.size(); ++i) {
    auto suffix = std::to_string(i);
    add("mesh_vertices_" + suffix, samples[i].vertices.to(at::kFloat));
    add("mesh_faces_" + suffix, samples[i].faces.to(at::kInt));
    add("sample_face_ids_" + suffix, samples[i].ids.to(at::kInt));
  }
  // np.savez_compressed receives a path here (not an open file handle) and
  // appends the suffix case-sensitively. Keep the requested path for logging.
  auto archive_output = output;
  if (!archive_output.string().ends_with(".npz"))
    archive_output += ".npz";
  save_result_npz(archive_output, fields, true);
  std::cout << "[Dataset] Saved " << samples.size() << " templates to "
            << output << '\n';
}
