// Offline benchmark driver: calls the unchanged production retarget workflow.
#include "umr/arguments.hpp"
#include "umr/profile.hpp"
#include "umr/retarget.hpp"
#include <chrono>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::cout << "__UMR_BENCH_READY__" << std::endl;
  std::string line;
  while (std::getline(std::cin, line)) {
    auto request = umr::parse_json(line);
    auto report = umr::Value::object();
    report.set("id", *request.find("id"));
    auto start = std::chrono::steady_clock::now();
    try {
      std::vector<std::string> cli;
      for (auto &item : request.find("argv")->items)
        cli.push_back(item.text);
      auto args = umr::parse_retarget_arguments(cli, argv[1]);
      if (auto *extra = request.find("extra"))
        for (auto &[key, value] : extra->entries)
          args.set(key, value);
      if (auto *audit = args.find("local_region_audit_dir"))
        if (!std::filesystem::create_directories(audit->text))
          throw umr::Error("FileExistsError", "Audit directory already exists");
      {
        umr::ProfileRun profile;
        umr::retarget_smpl_cached(std::move(args), argv[1]);
      }
      report.set("code", umr::Value::integer("0"));
    } catch (const std::exception &error) {
      report.set("code", umr::Value::integer("1"));
      report.set("error", umr::Value::string(error.what()));
    }
    report.set("seconds", umr::Value::floating(
                              std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - start)
                                  .count()));
    std::cout << "__UMR_BENCH_DONE__" << report.json() << std::endl;
  }
}
