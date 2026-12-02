#pragma once
#include "umr/config.hpp"
namespace umr {
std::filesystem::path prepare_robot_xml(const Value &args,
                                        const std::filesystem::path &root);
}
