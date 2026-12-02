#include "umr/hsi_config.hpp"
#include "umr/nr_pipeline.hpp"
#include <iostream>
int main(int argc, char **argv) {
  if (argc < 4)
    return 2;
  auto options = umr::parse_nr_pipeline_arguments(
      std::vector<std::string>(argv + 3, argv + argc), argv[1]);
  auto base = umr::load_hsi_config(options.find("config")->text,
                                   options.find("defaults")->text, argv[1]);
  std::cout << umr::nr_runtime_config(base, options, argv[2], argv[1]).json()
            << "\n";
}
