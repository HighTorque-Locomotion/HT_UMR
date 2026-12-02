#pragma once
#include <cstddef>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <sys/types.h>
#include <vector>
namespace umr {
// A shell-free native child. Each descriptor is close-on-exec, including the
// parent pipe ends, so simultaneously spawned workers cannot retain each other.
class ChildProcess {
  pid_t pid_ = -1;
  int input_ = -1, output_ = -1;
  std::string buffered_;
  int status_ = 0;

public:
  ChildProcess(const std::vector<std::string> &,
               const std::map<std::string, std::string> &environment = {},
               const std::filesystem::path &cwd = {});
  ChildProcess(const ChildProcess &) = delete;
  ChildProcess &operator=(const ChildProcess &) = delete;
  ~ChildProcess();
  void write_bytes(std::span<const std::byte>);
  void write_line(const std::string &);
  bool read_line(std::string &);
  void close_input();
  int wait();
  bool running();
  void terminate();
};
std::string native_executable();
std::filesystem::path native_ffmpeg();
} // namespace umr
