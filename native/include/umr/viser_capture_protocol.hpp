#pragma once
#include "umr/viser_camera.hpp"
#include "umr/viser_wire.hpp"
namespace umr {
Value viser_render_request(const std::string &uuid, const std::string &format,
                           int width, int height, ViserPoint position,
                           std::array<double, 4> wxyz, double fov);
Value viser_download_messages(const std::string &uuid,
                              const std::string &filename,
                              std::span<const std::byte>,
                              size_t chunk_size = 1024 * 1024);
Value viser_notification(const std::string &uuid, const std::string &title,
                         const std::string &body, bool success);
} // namespace umr
