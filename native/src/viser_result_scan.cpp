#include "umr/viser_result_scan.hpp"
#include <algorithm>
#include <minizip/unzip.h>
#include <pwd.h>
#include <set>
#include <unistd.h>
namespace umr {
namespace {
std::vector<uint32_t> decode(const std::string &text) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < text.size();) {
    unsigned char first = text[i];
    int n = first < 128                    ? 1
            : first >= 194 && first <= 223 ? 2
            : first >= 224 && first <= 239 ? 3
            : first >= 240 && first <= 244 ? 4
                                           : 0;
    uint32_t cp = n == 1 ? first : first & ((1u << (7 - n)) - 1);
    bool valid = n && i + n <= text.size();
    for (int j = 1; valid && j < n; ++j) {
      unsigned char c = text[i + j];
      valid = (c & 192) == 128;
      cp = (cp << 6) | (c & 63);
    }
    valid = valid && !(n == 2 && cp < 128) && !(n == 3 && cp < 2048) &&
            !(n == 4 && cp < 65536) && !(cp >= 0xd800 && cp <= 0xdfff) &&
            cp <= 0x10ffff;
    if (valid) {
      out.push_back(cp);
      i += n;
    } else {
      out.push_back(0xdc00 + first);
      ++i;
    } // Python filesystem surrogateescape.
  }
  return out;
}
template <size_t N>
bool contains(const std::pair<uint32_t, uint32_t> (&ranges)[N], uint32_t cp) {
  auto it = std::lower_bound(std::begin(ranges), std::end(ranges), cp,
                             [](auto &r, uint32_t c) { return r.second < c; });
  return it != std::end(ranges) && it->first <= cp;
}
std::vector<uint32_t> lower(const std::string &text) {
  static const std::pair<uint32_t, const char *> table[] = {
#include "umr/unicode_lower.inc"
  };
  static const std::pair<uint32_t, uint32_t> cased[] = {
#include "umr/unicode_cased.inc"
  };
  static const std::pair<uint32_t, uint32_t> ignorable[] = {
#include "umr/unicode_caseignorable.inc"
  };
  auto points = decode(text);
  std::vector<uint32_t> out;
  for (size_t i = 0; i < points.size(); ++i) {
    auto cp = points[i];
    if (cp == 0x3a3) {
      size_t before = i, after = i + 1;
      while (before && contains(ignorable, points[before - 1]))
        --before;
      while (after < points.size() && contains(ignorable, points[after]))
        ++after;
      if (before && contains(cased, points[before - 1]) &&
          (after == points.size() || !contains(cased, points[after]))) {
        out.push_back(0x3c2);
        continue;
      }
    }
    auto it = std::lower_bound(std::begin(table), std::end(table), cp,
                               [](auto &r, uint32_t c) { return r.first < c; });
    if (it != std::end(table) && it->first == cp) {
      auto mapped = decode(it->second);
      out.insert(out.end(), mapped.begin(), mapped.end());
    } else
      out.push_back(cp);
  }
  return out;
}
bool complete(const std::filesystem::path &path) {
  auto zip = unzOpen64(path.c_str());
  if (!zip)
    return false;
  struct Close {
    unzFile file;
    ~Close() { unzClose(file); }
  } close{zip};
  bool found = false;
  int status = unzGoToFirstFile(zip);
  while (status == UNZ_OK) {
    unz_file_info64 info{};
    if (unzGetCurrentFileInfo64(zip, &info, nullptr, 0, nullptr, 0, nullptr,
                                0) != UNZ_OK)
      return false;
    std::vector<char> name(info.size_filename + 1, 0);
    if (unzGetCurrentFileInfo64(zip, &info, name.data(), name.size(), nullptr,
                                0, nullptr, 0) != UNZ_OK)
      return false;
    found |= std::string(name.data(), info.size_filename) == "qpos.npy";
    status = unzGoToNextFile(zip);
  }
  return found && status == UNZ_END_OF_LIST_OF_FILE;
}
} // namespace
std::vector<std::filesystem::path>
scan_viser_result_files(const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  if (root.empty())
    return scan_viser_result_files(".");
  std::vector<fs::path> paths;
  std::error_code ec;
  if (!fs::is_directory(root, ec))
    return paths;
  fs::recursive_directory_iterator it(
      root, fs::directory_options::skip_permission_denied, ec),
      end;
  for (; it != end; it.increment(ec)) {
    if (ec) {
      ec.clear();
      continue;
    }
    const auto &p = it->path();
    auto relative = p.lexically_relative(root);
    bool hidden = false;
    for (auto &part : relative)
      if (part.string().starts_with('.')) {
        hidden = true;
        break;
      }
    if (hidden) {
      if (it->is_directory(ec))
        it.disable_recursion_pending();
      continue;
    }
    if (p.extension() == ".npz")
      paths.push_back(p);
  }
  std::stable_sort(paths.begin(), paths.end(), [](auto &a, auto &b) {
    return lower(a.generic_string()) < lower(b.generic_string());
  });
  std::erase_if(paths, [](auto &p) { return !complete(p); });
  return paths;
}
Value viser_result_labels(const std::filesystem::path &root,
                          const std::vector<std::filesystem::path> &paths) {
  auto labels = Value::array();
  std::set<std::string> used;
  for (auto &p : paths) {
    auto relative = p.lexically_relative(root);
    auto label = relative.empty() || relative.string().starts_with("../")
                     ? p.filename().string()
                     : relative.generic_string();
    if (used.contains(label))
      label = p.string();
    used.insert(label);
    labels.items.push_back(Value::string(label));
  }
  return labels;
}
} // namespace umr

namespace umr {
std::string viser_recording_prefix(const std::string &name) {
  static const std::pair<uint32_t, uint32_t> alnum[] = {
#include "umr/unicode_alnum.inc"
  };
  std::string out;
  for (auto cp : decode(name)) {
    if (cp != '-' && cp != '_' && !contains(alnum, cp)) {
      out += '_';
      continue;
    }
    if (cp < 128)
      out += char(cp);
    else if (cp < 2048) {
      out += char(192 | (cp >> 6));
      out += char(128 | (cp & 63));
    } else if (cp < 65536) {
      out += char(224 | (cp >> 12));
      out += char(128 | ((cp >> 6) & 63));
      out += char(128 | (cp & 63));
    } else {
      out += char(240 | (cp >> 18));
      out += char(128 | ((cp >> 12) & 63));
      out += char(128 | ((cp >> 6) & 63));
      out += char(128 | (cp & 63));
    }
  }
  auto first = out.find_first_not_of('_');
  return first == std::string::npos
             ? "umr_recording"
             : out.substr(first, out.find_last_not_of('_') - first + 1);
}
} // namespace umr

namespace umr {
std::filesystem::path resolve_viser_result_directory(const std::string &text) {
  std::string path = text.empty() ? "." : text;
  if (path.starts_with('~')) {
    auto slash = path.find('/');
    auto user = path.substr(1, slash == std::string::npos ? std::string::npos
                                                          : slash - 1);
    std::string home;
    if (user.empty() && std::getenv("HOME"))
      home = std::getenv("HOME");
    else {
      struct passwd entry{}, *found = nullptr;
      std::vector<char> buffer(16384);
      int error = user.empty() ? getpwuid_r(getuid(), &entry, buffer.data(),
                                            buffer.size(), &found)
                               : getpwnam_r(user.c_str(), &entry, buffer.data(),
                                            buffer.size(), &found);
      if (error || !found)
        throw Error("RuntimeError", "Could not determine home directory.");
      home = entry.pw_dir;
    }
    path = home + (slash == std::string::npos ? "" : path.substr(slash));
    if (path.empty())
      path = ".";
  }
  return std::filesystem::weakly_canonical(std::filesystem::absolute(path));
}
} // namespace umr
