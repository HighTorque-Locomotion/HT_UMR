#pragma once
#include "umr/array.hpp"
#include "umr/value.hpp"
#include <filesystem>
#include <functional>
#include <memory>
namespace umr {
struct PreparedViewClip {
  std::filesystem::path path, xml;
  Array qpos;
  Cache overlays;
  double fps = 30.;
  size_t total_frames = 0;
  // Own patched XML and source-object files until the active scene is unloaded.
  std::shared_ptr<void> resources;
};
using ViewClipLoader =
    std::function<PreparedViewClip(const std::filesystem::path &)>;
PreparedViewClip prepare_view_clip(const Value &,
                                   const std::filesystem::path &root);
} // namespace umr
