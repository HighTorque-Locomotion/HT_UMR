#pragma once
#include "umr/viser_image.hpp"
#include <cstddef>
namespace umr {
std::vector<std::byte> encode_viser_png(const ViserImage &);
}
