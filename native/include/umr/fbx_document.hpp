#pragma once
#include "umr/value.hpp"
#include <filesystem>
#include <vector>
namespace umr {
struct FbxProperty {
  char type = 0;
  int64_t integer = 0;
  double real = 0;
  std::string text;
  std::vector<double> numbers;
  std::vector<int64_t> integers;
};
struct FbxNode {
  std::string name;
  std::vector<FbxProperty> properties;
  std::vector<FbxNode> children;
  const FbxNode *find(const std::string &) const;
};
struct FbxDocument {
  uint32_t version = 0;
  std::vector<FbxNode> nodes;
  const FbxNode *find(const std::string &) const;
};
FbxDocument read_fbx_document(const std::filesystem::path &);
} // namespace umr
