#pragma once
#include "umr/motion.hpp"
#include <list>
#include <map>
#include <tuple>
namespace umr {
struct BodyBatchOptions {
  int batch_size = 32, requested_batch_size = 0, max_batch_size = 10000;
  double safety_factor = .8;
  std::string device = "cpu";
};
struct BatchProbe {
  int maximum, tested_limit;
  bool limit_oom;
};
class BodyRuntime {
  using Key = std::tuple<std::string, std::string, int, std::string>;
  using RuntimeKey = std::tuple<std::string, std::string, std::string>;
  struct Entry {
    Key key;
    std::shared_ptr<SmplxModel> model;
  };
  std::list<Entry> models_;
  std::map<Key, BatchProbe> probes_;
  std::map<RuntimeKey, int> limits_;
  size_t cache_max_;
  std::shared_ptr<SmplxModel> cached(const std::filesystem::path &,
                                     const std::string &, int, at::Device);

public:
  BodyRuntime();
  BatchProbe probe(const std::filesystem::path &, const std::string &, int,
                   at::Device);
  BodyOutput motion(const std::filesystem::path &, const SmplMotion &,
                    const std::vector<int32_t> &, const BodyBatchOptions &);
};
at::Device resolve_body_device(std::string requested);
} // namespace umr
