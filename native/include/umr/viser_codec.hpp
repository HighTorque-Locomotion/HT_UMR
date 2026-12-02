#pragma once
#include "umr/viser_image.hpp"
#include <cstddef>
#include <span>
namespace umr {
ViserImage decode_viser_render(std::span<const std::byte>);
}
