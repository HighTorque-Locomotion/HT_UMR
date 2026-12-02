#ifdef UMR_LAFAN_CONVERT
#include "umr/lafan.hpp"
#endif
#ifdef UMR_CHARACTER_RETARGET
#include "umr/character_retarget.hpp"
#endif
#ifdef UMR_CHARACTER_PIPELINE
#include "umr/character_pipeline.hpp"
#endif
#ifdef UMR_VIEW_RENDER
#include "umr/view_workflow.hpp"
#endif
#include "umr/nr_pipeline.hpp"
#ifdef UMR_GRAIL_ASSETS
#include "umr/grail_asset_cli.hpp"
#endif
#ifdef UMR_REGION_PREPARE
#include "umr/region_prepare.hpp"
#endif
#include "umr/arguments.hpp"
#include "umr/array.hpp"
#include "umr/config.hpp"
#include "umr/profile.hpp"
#include <csignal>
#include <iostream>
#ifdef UMR_TRAINING_WORKFLOW
#include "umr/correspondence_dataset.hpp"
#include "umr/training_workflow.hpp"
#endif
#ifdef UMR_RETARGET_WORKFLOW
#include "umr/retarget.hpp"
#endif
#ifdef UMR_SOURCE_WORKFLOW
#include "umr/source_setup.hpp"
#endif
#include <string_view>
#ifdef UMR_PIPELINE
#include "umr/adapt_prepare.hpp"
#include "umr/adapt_viewer.hpp"
#include "umr/batch.hpp"
#include "umr/hiphi_batch.hpp"
#include "umr/hsi_pipeline.hpp"
#include "umr/object_asset_cli.hpp"
#include "umr/pipeline.hpp"
#endif
namespace {
umr::Value adapt_standalone_arguments(const std::vector<std::string> &cli,
                                      bool viewer) {
  auto schema = umr::Value::object(), flags = umr::Value::array();
  std::vector<std::string> names =
      viewer ? std::vector<std::string>{"config", "dataset", "slots"}
             : std::vector<std::string>{"config", "force"};
  for (const auto &name : names) {
    auto spec = umr::Value::object(), spellings = umr::Value::array();
    spellings.items.push_back(umr::Value::string("--" + name));
    spec.set("flags", spellings);
    spec.set("dest", umr::Value::string(name));
    spec.set("type", umr::Value::string("Path"));
    spec.set("action",
             umr::Value::string(name == "force" ? "store_true" : "store"));
    spec.set("default",
             name == "force" ? umr::Value::logical(false) : umr::Value{});
    spec.set("required", umr::Value::logical(name == "config"));
    spec.set("choices", umr::Value{});
    flags.items.push_back(spec);
  }
  schema.set("flags", flags);
  return umr::parse_schema_arguments(cli, schema);
}
umr::Value workflow_arguments(const std::vector<std::string> &cli,
                              const std::filesystem::path &root) {
  std::vector<std::string> rest;
  umr::Value extra = umr::Value::object();
  for (size_t i = 0; i < cli.size(); ++i) {
    if (cli[i] == "--local-region-prepared" ||
        cli[i] == "--local-region-audit-dir" ||
        cli[i] == "--trajectory-trace") {
      auto key = cli[i] == "--trajectory-trace" ? "trajectory_trace"
                 : cli[i] == "--local-region-prepared"
                     ? "local_region_prepared"
                     : "local_region_audit_dir";
      if (++i == cli.size())
        throw umr::Error("ArgumentError", "Missing local region path");
      extra.set(key,
                umr::Value::string(std::filesystem::absolute(cli[i]).string()));
    } else
      rest.push_back(cli[i]);
  }
  if (auto *prepared = extra.find("local_region_prepared")) {
    rest.push_back("--slots");
    rest.push_back(
        (std::filesystem::path(prepared->text) / "constrained_slots.npz")
            .string());
  }
  auto args = umr::parse_retarget_arguments(rest, root);
  for (auto &[key, value] : extra.entries)
    args.set(key, value);
  if (auto *directory = extra.find("local_region_audit_dir")) {
    if (!extra.find("local_region_prepared"))
      throw umr::Error("ArgumentError",
                       "Local region audit requires prepared regions");
    if (!std::filesystem::create_directories(directory->text))
      throw umr::Error("FileExistsError", "Audit directory already exists");
  }
  return args;
}
} // namespace
int main(int argc, char **argv) {
  try {
#ifdef UMR_CHARACTER_PIPELINE
    if (argc >= 5 && std::string_view(argv[2]) == "--root" &&
        (std::string_view(argv[1]) == "character-pipeline" ||
         std::string_view(argv[1]) == "inspect-character-pipeline")) {
      auto options =
          umr::parse_pipeline_arguments({argv + 4, argv + argc}, false, true);
      if (std::string_view(argv[1]) == "character-pipeline")
        umr::execute_character_pipeline(options, argv[3]);
      else
        std::cout << umr::describe_character_pipeline(
                         umr::load_character_pipeline_config(
                             options.find("config")->text, argv[3]),
                         argv[3])
                         .json()
                  << '\n';
      return 0;
    }
#endif
#ifdef UMR_CHARACTER_RETARGET
    if (argc >= 5 && std::string_view(argv[1]) == "character-retarget" &&
        std::string_view(argv[2]) == "--root") {
      umr::ProfileRun profile;
      umr::retarget_character(
          umr::parse_character_arguments({argv + 4, argv + argc}, argv[3]),
          argv[3]);
      return 0;
    }
#endif
#ifdef UMR_VIEW_RENDER
    if (argc >= 4 && std::string_view(argv[1]) == "view" &&
        std::string_view(argv[2]) == "--root") {
      umr::run_view_workflow(
          umr::parse_view_arguments({argv + 4, argv + argc}, argv[3]), argv[3]);
      return 0;
    }
#endif
#ifdef UMR_GRAIL_ASSETS
    if (argc == 2 && std::string_view(argv[1]) == "grail-asset-worker") {
      umr::run_grail_asset_worker();
      return 0;
    }
    if (argc >= 4 && std::string_view(argv[1]) == "prepare-grail-objects" &&
        std::string_view(argv[2]) == "--root")
      return umr::run_grail_asset_cli(
          std::vector<std::string>(argv + 4, argv + argc), argv[3]);
#endif
#if defined(UMR_RETARGET_WORKFLOW) && defined(UMR_SOURCE_WORKFLOW)
    if (argc == 4 &&
        (std::string_view(argv[1]) == "cpu-worker" ||
         std::string_view(argv[1]) == "source-worker") &&
        std::string_view(argv[2]) == "--root") {
      umr::BodyRuntime runtime;
      std::string line;
      while (std::getline(std::cin, line)) {
        auto request = umr::parse_json(line);
        auto *identity = request.find("id"), *arguments = request.find("argv");
        int code = 0;
        auto failure = umr::Value::object();
        try {
          umr::ProfileRun profile;
          if (!arguments || arguments->kind != umr::Value::Kind::Array)
            throw umr::Error("TypeError", "Worker argv must be an array");
          std::vector<std::string> cli;
          for (auto &v : arguments->items) {
            if (v.kind != umr::Value::Kind::String)
              throw umr::Error("TypeError", "Worker argv must contain strings");
            cli.push_back(v.text);
          }
          auto args = workflow_arguments(cli, argv[3]);
          if (std::string_view(argv[1]) == "cpu-worker") {
            args.set("native_batch_source", umr::Value::logical(true));
            umr::retarget_smpl_cached(std::move(args), argv[3]);
          } else {
            auto *destination = args.find("source_feature_cache");
            if (!destination || destination->kind == umr::Value::Kind::Null)
              throw umr::Error("ValueError",
                               "Source worker requires --source-feature-cache");
            auto setup = umr::prepare_smpl_source(args, argv[3]);
            umr::build_smpl_source_features(
                destination->text, runtime, args.find("smplx_model_dir")->text,
                setup.motion, setup.frames, setup.reference, setup.faces,
                setup.binding, setup.parts, setup.selected, setup.options);
          }
        } catch (const umr::Error &error) {
          std::cerr << "[NativeWorker] " << error.what() << std::endl;
          code = error.category == "ArgumentError" ? 2 : 1;
          failure.set("category", umr::Value::string(error.category));
          failure.set("message", umr::Value::string(error.what()));
        } catch (const std::exception &error) {
          std::cerr << "[NativeWorker] " << error.what() << std::endl;
          code = 1;
          failure.set("category", umr::Value::string("RuntimeError"));
          failure.set("message", umr::Value::string(error.what()));
        }
        if (!identity)
          throw umr::Error("KeyError", "id");
        auto reply = umr::Value::object();
        reply.set("id", *identity);
        reply.set("code", umr::Value::integer(std::to_string(code)));
        if (code && std::string_view(argv[1]) == "source-worker")
          reply.set("error", failure);
        std::cout << "__UMR_WORKER_DONE__" << reply.json() << std::endl;
      }
      return 0;
    }
#endif
#ifdef UMR_REGION_PREPARE
    if (argc >= 5 && std::string_view(argv[1]) == "capture-regions" &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli;
      for (int i = 4; i < argc; ++i)
        cli.emplace_back(argv[i]);
      auto capture = umr::parse_region_capture_arguments(cli);
      umr::capture_regions(capture, argv[3], capture.find("out")->text);
      return 0;
    }
#endif
#ifdef UMR_REGION_PREPARE
    if (argc >= 5 && std::string_view(argv[1]) == "prepare-regions" &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli;
      for (int i = 4; i < argc; ++i)
        cli.emplace_back(argv[i]);
      umr::prepare_regions(umr::parse_region_prepare_arguments(cli, argv[3]));
      return 0;
    }
#endif
#ifdef UMR_PIPELINE
    if (argc >= 4 && std::string_view(argv[1]) == "nr-pipeline" &&
        std::string_view(argv[2]) == "--root") {
      umr::execute_nr_pipeline(
          umr::parse_nr_pipeline_arguments(
              std::vector<std::string>(argv + 4, argv + argc), argv[3]),
          argv[3]);
      return 0;
    }
    if (argc >= 4 && std::string_view(argv[1]) == "adapt-pipeline" &&
        std::string_view(argv[2]) == "--root") {
      auto cli = std::vector<std::string>(argv + 4, argv + argc);
      if (std::none_of(cli.begin(), cli.end(), [](const std::string &arg) {
            return arg == "--config" || arg.starts_with("--config=");
          })) {
        cli.push_back("--config");
        cli.push_back((std::filesystem::path(argv[3]) /
                       "robot_configs/"
                       "humanoid_retarget_unitree_g1_racket_example_adapt.json")
                          .string());
      }
      auto options = umr::parse_pipeline_arguments(cli, true);
      options.set("native_adapt", umr::Value::logical(true));
      umr::run_pipeline(umr::load_config(options.find("config")->text, argv[3]),
                        options, argv[3]);
      return 0;
    }
    if (argc >= 4 && std::string_view(argv[1]) == "adapt-viewer" &&
        std::string_view(argv[2]) == "--root") {
      auto args = adapt_standalone_arguments({argv + 4, argv + argc}, true);
      auto config = umr::load_config(args.find("config")->text, argv[3]);
      std::filesystem::path dataset =
          args.find("dataset")->truth()
              ? std::filesystem::path(args.find("dataset")->text)
              : umr::pipeline_correspondence_path(config, argv[3], false);
      std::filesystem::path slots =
          args.find("slots")->truth()
              ? std::filesystem::path(args.find("slots")->text)
              : umr::pipeline_correspondence_path(config, argv[3], true);
      umr::export_adapt_viewer(config, argv[3], dataset, slots);
      return 0;
    }
    if (argc >= 4 && std::string_view(argv[1]) == "adapt-prepare" &&
        std::string_view(argv[2]) == "--root") {
      umr::run_adapt_prepare(std::vector<std::string>(argv + 4, argv + argc),
                             argv[3]);
      return 0;
    }
    if (argc >= 4 && std::string_view(argv[1]) == "hiphi-batch" &&
        std::string_view(argv[2]) == "--root")
      return umr::run_hiphi_batch(
          std::vector<std::string>(argv + 4, argv + argc), argv[3]);
    if (argc >= 4 && std::string_view(argv[1]) == "prepare-hiphi-object" &&
        std::string_view(argv[2]) == "--root") {
      umr::run_hiphi_asset_cli(std::vector<std::string>(argv + 4, argv + argc),
                               argv[3]);
      return 0;
    }
    if (argc >= 4 &&
        (std::string_view(argv[1]) == "hsi-pipeline" ||
         std::string_view(argv[1]) == "hiphi-pipeline") &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli(argv + 4, argv + argc);
      auto options = umr::parse_hsi_arguments(
          cli, argv[3], std::string_view(argv[1]) == "hiphi-pipeline");
      umr::execute_hsi_pipeline(options, argv[3]);
      return 0;
    }
    if (argc >= 5 && std::string_view(argv[1]) == "batch" &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli;
      for (int i = 4; i < argc; ++i)
        cli.emplace_back(argv[i]);
      return umr::run_batch(umr::parse_batch_arguments(cli, argv[3]), argv[3]);
    }
#endif
#ifdef UMR_PIPELINE
    if (argc >= 5 &&
        (std::string_view(argv[1]) == "inspect-batch" ||
         std::string_view(argv[1]) == "inspect-batch-args") &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli;
      for (int i = 4; i < argc; ++i)
        cli.emplace_back(argv[i]);
      auto args = umr::parse_batch_arguments(cli, argv[3]);
      std::cout << (std::string_view(argv[1]) == "inspect-batch-args"
                        ? args
                        : umr::describe_batch(args, argv[3]))
                       .json()
                << std::endl;
      return 0;
    }
#endif
#ifdef UMR_PIPELINE
    if (argc >= 5 &&
        (std::string_view(argv[1]) == "pipeline" ||
         std::string_view(argv[1]) == "inspect-pipeline" ||
         std::string_view(argv[1]) == "inspect-pipeline-config") &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli;
      for (int i = 4; i < argc; ++i)
        cli.emplace_back(argv[i]);
      auto options = umr::parse_pipeline_arguments(cli);
      if (std::string_view(argv[1]) == "pipeline")
        umr::execute_pipeline(options, argv[3]);
      else {
        auto config = umr::load_pipeline_config(
            options.find("config")->text, argv[3], *options.find("defaults"));
        std::cout << (std::string_view(argv[1]) == "inspect-pipeline-config"
                          ? config
                          : umr::describe_pipeline(config, argv[3]))
                         .json()
                  << "\n";
      }
      return 0;
    }
#endif

#ifdef UMR_PIPELINE
    if (argc >= 4 &&
        std::string_view(argv[1]) == "build-adapt-correspondence" &&
        std::string_view(argv[2]) == "--root") {
      auto args = adapt_standalone_arguments({argv + 4, argv + argc}, false);
      bool force = args.find("force")->truth();
      auto config = umr::load_config(args.find("config")->text, argv[3]);
      std::filesystem::path out =
          umr::pipeline_correspondence_path(config, argv[3], false);
      if (force || !std::filesystem::exists(out))
        umr::build_adapt_correspondence_dataset(config, argv[3], out);
      return 0;
    }
#endif
#ifdef UMR_TRAINING_WORKFLOW
    if (argc >= 4 && std::string_view(argv[2]) == "--root" &&
        (std::string_view(argv[1]) == "build-dataset" ||
         std::string_view(argv[1]) == "inspect-dataset-args")) {
      auto args =
          umr::parse_dataset_arguments({argv + 4, argv + argc}, argv[3]);
      if (std::string_view(argv[1]) == "inspect-dataset-args")
        std::cout << args.json() << '\n';
      else
        umr::build_dataset_cli(args, argv[3]);
      return 0;
    }
    if (argc == 8 && std::string_view(argv[1]) == "build-correspondence" &&
        std::string_view(argv[2]) == "--root" &&
        std::string_view(argv[4]) == "--config" &&
        std::string_view(argv[6]) == "--out") {
      auto config = umr::load_config(argv[5], argv[3]);
      umr::build_correspondence_dataset(config, argv[3], argv[7]);
      return 0;
    }
    if (argc >= 2 && std::string_view(argv[1]) == "train-correspondence") {
      std::vector<std::string> args;
      for (int i = 2; i < argc; ++i)
        args.emplace_back(argv[i]);
      umr::train_correspondence(umr::parse_training_arguments(args));
      return 0;
    }
#endif
    if (argc >= 2 && std::string_view(argv[1]) == "inspect-training-args") {
      std::vector<std::string> args;
      for (int i = 2; i < argc; ++i)
        args.emplace_back(argv[i]);
      std::cout << umr::parse_training_arguments(args).json() << '\n';
      return 0;
    }
#ifdef UMR_SOURCE_WORKFLOW
    if (argc >= 5 && std::string_view(argv[1]) == "prepare-source-cache" &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli;
      for (int i = 4; i < argc; ++i)
        cli.emplace_back(argv[i]);
      umr::ProfileRun profile;
      auto args = workflow_arguments(cli, argv[3]);
      auto *destination = args.find("source_feature_cache");
      if (!destination || destination->kind == umr::Value::Kind::Null)
        throw umr::Error("ValueError", "--source-feature-cache is required");
      auto setup = umr::prepare_smpl_source(args, argv[3]);
      umr::BodyRuntime runtime;
      umr::build_smpl_source_features(
          destination->text, runtime, args.find("smplx_model_dir")->text,
          setup.motion, setup.frames, setup.reference, setup.faces,
          setup.binding, setup.parts, setup.selected, setup.options);
      return 0;
    }
#endif
#ifdef UMR_RETARGET_WORKFLOW
    if (argc >= 4 && std::string_view(argv[1]) == "retarget-accelerated" &&
        std::string_view(argv[2]) == "--root") {
      std::string backend = "cpp";
      auto validate_backend = [&] {
        if (backend != "native" && backend != "cpp" && backend != "cpp_core")
          throw umr::Error("ArgumentError", "invalid backend: " + backend);
      };
      int first = 4;
      while (first < argc) {
        std::string option = argv[first];
        if (option == "--") {
          ++first;
          break;
        }
        if (option == "-h" || option == "--help" || option == "--hel" ||
            option == "--he" || option == "--h") {
          std::cout << "Usage: umr-native retarget-accelerated --root ROOT "
                       "[--backend {native,cpp,cpp_core}] -- "
                       "RETARGET_ARGS\nDefault backend: cpp\n";
          return 0;
        }
        auto equals = option.find('=');
        auto name = option.substr(0, equals);
        bool selector = name.starts_with("--") &&
                        std::string("--backend").starts_with(name);
        if (selector && equals == std::string::npos) {
          if (++first == argc)
            throw umr::Error("ArgumentError", "--backend requires a value");
          backend = argv[first++];
          validate_backend();
        } else if (selector) {
          backend = option.substr(equals + 1);
          validate_backend();
          ++first;
        } else if (option.starts_with("-"))
          throw umr::Error("ArgumentError",
                           "unrecognized arguments: " + option);
        else
          break;
      }
      umr::ProfileRun profile;
      auto args = workflow_arguments({argv + first, argv + argc}, argv[3]);
      args.set("native_legacy_backend", umr::Value::string(backend));
      umr::retarget_smpl_cached(std::move(args), argv[3]);
      return 0;
    }
    if (argc >= 5 &&
        (std::string_view(argv[1]) == "retarget" ||
         std::string_view(argv[1]) == "retarget-batch") &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> cli;
      for (int i = 4; i < argc; ++i)
        cli.emplace_back(argv[i]);
      umr::ProfileRun profile;
      auto args = workflow_arguments(cli, argv[3]);
      if (std::string_view(argv[1]) == "retarget-batch")
        args.set("native_batch_source", umr::Value::logical(true));
      umr::retarget_smpl_cached(args, argv[3]);
      return 0;
    }
#endif
    if (argc >= 5 && std::string_view(argv[1]) == "inspect-args" &&
        std::string_view(argv[2]) == "--root") {
      std::vector<std::string> args;
      for (int i = 4; i < argc; ++i)
        args.emplace_back(argv[i]);
      std::cout << umr::parse_retarget_arguments(args, argv[3]).json() << '\n';
      return 0;
    }
#ifdef UMR_LAFAN_CONVERT
    if (argc >= 2 && std::string_view(argv[1]) == "convert-lafan") {
      std::filesystem::path input, model, output;
      std::string type = "smplx";
      for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        if (++i == argc)
          throw umr::Error("ArgumentError", "Missing value for " + key);
        if (key == "--bvh-file" || key == "--bvh_file")
          input = argv[i];
        else if (key == "--model-path" || key == "--smplx_model_path")
          model = argv[i];
        else if (key == "--out" || key == "--output_file")
          output = argv[i];
        else if (key == "--model-type" || key == "--model_type")
          type = argv[i];
        else
          throw umr::Error("ArgumentError",
                           "Unknown LAFAN conversion option: " + key);
      }
      if (input.empty() || model.empty() || output.empty())
        throw umr::Error(
            "ArgumentError",
            "convert-lafan requires --bvh-file, --model-path and --out");
      umr::convert_lafan(input, model, output, type);
      return 0;
    }
#endif
    if (argc == 4 && std::string_view(argv[1]) == "copy-cache") {
      auto arrays = umr::load_cache(argv[2]);
      umr::save_cache(argv[3], arrays);
      std::cout << "{\"status\":\"ok\"}\n";
      return 0;
    }
    if (argc != 5 || std::string_view(argv[1]) != "inspect-config" ||
        std::string_view(argv[2]) != "--root")
      throw umr::Error("ValueError",
                       "Usage: umr-native inspect-config --root ROOT CONFIG; "
                       "prepare-source-cache --root ROOT --config CONFIG; "
                       "retarget --root ROOT --config CONFIG");
    std::cout << umr::load_config(argv[4], argv[3]).json() << '\n';
    return 0;
  } catch (const umr::Error &e) {
    if (e.category == "HelpRequested") {
      std::cout << e.what();
      return 0;
    }
    auto out = umr::Value::object();
    out.set("error", umr::Value::string(e.category));
    out.set("message", umr::Value::string(e.what()));
    std::cerr << out.json() << '\n';
    if (e.category == "KeyboardInterrupt") {
      std::signal(SIGINT, SIG_DFL);
      std::raise(SIGINT);
      return 130;
    }
    return e.category == "ArgumentError" ? 2 : 1;
  } catch (const std::exception &e) {
    auto out = umr::Value::object();
    out.set("error", umr::Value::string("RuntimeError"));
    out.set("message", umr::Value::string(e.what()));
    std::cerr << out.json() << '\n';
    return 1;
  }
}
