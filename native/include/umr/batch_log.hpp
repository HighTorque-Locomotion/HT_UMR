#pragma once
#include <algorithm>
#include <functional>
#include <regex>
#include <string>
#include <vector>

namespace umr {
// The no-progress-bar run_one policy from humanoid_retarget_pipeline_batch.py.
// Protocol profile/done records are handled by the caller before reaching here.
class BatchChildLog {
  bool compact_;
  long long cap_;
  std::string prefix_;
  std::function<void(const std::string &)> emit_;
  std::vector<std::string> tail_;
  static std::string rstrip(std::string s) {
    auto end = s.find_last_not_of(" \t\n\r\v\f");
    s.resize(end == std::string::npos ? 0 : end + 1);
    return s;
  }
  static std::string strip(std::string s) {
    s = rstrip(std::move(s));
    auto start = s.find_first_not_of(" \t\n\r\v\f");
    return start == std::string::npos ? "" : s.substr(start);
  }
public:
  BatchChildLog(bool compact, long long cap, std::string prefix,
                std::function<void(const std::string &)> emit)
      : compact_(compact), cap_(cap), prefix_(std::move(prefix)),
        emit_(std::move(emit)) {}
  void line(const std::string &raw) {
    auto clean = strip(raw);
    // Match parse_progress_line: startswith(prefix), followed by two integers.
    static const std::regex progress(
        R"(^__HUMANOID_BATCH_PROGRESS__\S*\s+[+-]?[0-9]+\s+[+-]?[0-9]+(?:\s|$))");
    if (std::regex_search(clean, progress))
      return;
    tail_.push_back(rstrip(raw));
    if (static_cast<long long>(tail_.size()) > cap_)
      tail_.erase(tail_.begin());
    auto filtered = rstrip(raw);
    if (compact_) {
      filtered = clean;
      auto cr = filtered.rfind('\r');
      if (cr != std::string::npos)
        filtered = strip(filtered.substr(cr + 1));
      bool keep = false;
      for (auto marker : {"source=", "retarget:", "saved ", "Traceback",
                          "Error", "Exception", "FileNotFoundError",
                          "ValueError", "RuntimeError"})
        keep = keep || filtered.find(marker) != std::string::npos;
      if (!keep)
        filtered.clear();
    }
    if (!filtered.empty())
      emit_(prefix_ + " " + filtered);
  }
  void finished(int code, const std::string &config) {
    if (!code)
      return;
    emit_(prefix_ + " FAILED code=" + std::to_string(code) +
          " temp_config=" + config);
    if (compact_)
      for (const auto &line : tail_)
        emit_(prefix_ + " tail> " + line);
  }
};
} // namespace umr
