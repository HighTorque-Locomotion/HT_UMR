#pragma once
#include "umr/viser_wire.hpp"
#include <array>
#include <map>
#include <mujoco/mujoco.h>
#include <set>
namespace umr {
struct ViserScene {
  Value messages = Value::array();
  std::vector<WireBytes> buffers;
  std::set<std::string> names;
  std::map<int, std::string> bodies;
  std::map<std::string, std::array<double, 3>> positions;
  std::map<std::string, std::array<double, 4>> orientations;
  // Purge retained per-axis state immediately before each replacement create.
  // This is a buffer operation, not a message sent to the browser.
  std::map<size_t, std::string> replacement_purges;
  Value defaults(const std::string &) const;
  Value binary(std::span<const std::byte>, const std::string &dtype);
  void node(const std::string &type, const std::string &name, Value props,
            std::array<double, 3> position = {0, 0, 0},
            std::array<double, 4> wxyz = {1, 0, 0, 0},
            bool virtual_node = false);
  void pose(const std::string &, std::array<double, 3>, std::array<double, 4>,
            bool position_first = false);
  void add_model(const mjModel *, const mjData *,
                 const std::string &root = "/world");
  void update_bodies(const mjData *);
  void remove_by_name(std::string);
};
} // namespace umr
