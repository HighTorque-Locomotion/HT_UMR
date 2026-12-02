#include "umr/array.hpp"
#include "umr/profile.hpp"
#include "umr/unicode_digits.hpp"
#include "umr/value.hpp"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <minizip/unzip.h>
#include <minizip/zip.h>
#include <regex>
#include <sstream>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>
namespace umr {
namespace fs = std::filesystem;
namespace {
bool cache_filename(const std::string &name) {
  if (!name.ends_with(".npy"))
    return false;
  size_t p = 0, count = 0, end = name.size() - 4;
  while (p < end) {
    unsigned char c = name[p++];
    uint32_t cp = c;
    int extra = 0;
    if (c >= 0xf0) {
      cp = c & 7;
      extra = 3;
    } else if (c >= 0xe0) {
      cp = c & 15;
      extra = 2;
    } else if (c >= 0xc0) {
      cp = c & 31;
      extra = 1;
    } else if (c >= 128)
      return false;
    for (int i = 0; i < extra; ++i) {
      if (p == end)
        return false;
      unsigned char v = name[p++];
      if ((v & 192) != 128)
        return false;
      cp = (cp << 6) | (v & 63);
    }
    bool digit = false;
    for (auto [first, last] : decimal_digits)
      if (cp >= first && cp <= last) {
        digit = true;
        break;
      }
    if (!digit)
      return false;
    ++count;
  }
  return count == 8;
}
std::string filename(size_t i) {
  std::ostringstream s;
  s << std::setw(8) << std::setfill('0') << i << ".npy";
  return s.str();
}
struct Temp {
  fs::path path;
  ~Temp() {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  }
};
void zip_bytes(zipFile file, const std::byte *data, size_t size) {
  while (size) {
    unsigned count = static_cast<unsigned>(std::min(size, size_t(1 << 20)));
    if (zipWriteInFileInZip(file, data, count) != ZIP_OK)
      throw Error("OSError", "NPZ write failed");
    data += count;
    size -= count;
  }
}
} // namespace
static Cache load_cache_selected(const fs::path &path,
                                 const std::set<std::string> *fields) {
  Cache out;
  if (fs::is_directory(path)) {
    std::ifstream file(path / "manifest.json");
    if (!file)
      throw Error("FileNotFoundError", "Missing cache manifest");
    std::ostringstream s;
    s << file.rdbuf();
    auto manifest = parse_json(s.str());
    auto *version = manifest.find("version");
    auto *arrays = manifest.find("arrays");
    if (!version ||
        !((version->kind == Value::Kind::Integer && version->text == "1") ||
          (version->kind == Value::Kind::Float && version->real == 1) ||
          (version->kind == Value::Kind::Bool && version->boolean)) ||
        !arrays || arrays->kind != Value::Kind::Object)
      throw Error("ValueError", "Invalid source cache manifest");

    for (auto &[key, v] : arrays->entries) {
      if (fields && !fields->contains(key))
        continue;
      if (v.kind != Value::Kind::String || !cache_filename(v.text))
        throw Error("ValueError", "Invalid source cache array filename");
      auto p = path / v.text;
      if (fs::is_symlink(p))
        throw Error("ValueError", "Source cache arrays must not be symlinks");
      out.emplace_back(key, read_npy(p));
    }
    return out;
  }
  unzFile zip = unzOpen64(path.c_str());
  if (!zip)
    throw Error("ValueError", "Invalid NPZ archive: " + path.string());
  try {
    struct Member {
      unz64_file_pos position;
      uint64_t size;
    };
    std::map<std::string, Member> members;
    std::vector<std::string> keys;
    std::set<std::string> seen;
    int status = unzGoToFirstFile(zip);
    while (status == UNZ_OK) {
      unz_file_info64 info{};
      if (unzGetCurrentFileInfo64(zip, &info, nullptr, 0, nullptr, 0, nullptr,
                                  0) != UNZ_OK)
        throw Error("ValueError", "Invalid ZIP member");
      std::vector<char> name(info.size_filename + 1, 0);
      if (unzGetCurrentFileInfo64(zip, &info, name.data(), name.size(), nullptr,
                                  0, nullptr, 0) != UNZ_OK)
        throw Error("ValueError", "Invalid ZIP filename");
      std::string filename(name.data(), info.size_filename);
      unz64_file_pos position{};
      if (unzGetFilePos64(zip, &position) != UNZ_OK)
        throw Error("ValueError", "Invalid ZIP position");
      // ZipFile.NameToInfo retains the last duplicate member. The cache dict
      // retains the first insertion position of each normalized key.
      members[filename] = {position, info.uncompressed_size};
      auto key = filename.ends_with(".npy")
                     ? filename.substr(0, filename.size() - 4)
                     : filename;
      if ((!fields || fields->contains(key)) && seen.insert(key).second)
        keys.push_back(key);
      status = unzGoToNextFile(zip);
    }
    if (status != UNZ_END_OF_LIST_OF_FILE)
      throw Error("ValueError", "Invalid ZIP directory");
    for (auto &key : keys) {
      // NpzFile gives an exact raw filename precedence over the .npy alias.
      auto &member = members.at(members.contains(key) ? key : key + ".npy");
      if (unzGoToFilePos64(zip, &member.position) != UNZ_OK)
        throw Error("ValueError", "Invalid ZIP member position");
      if (member.size > std::numeric_limits<size_t>::max())
        throw Error("ValueError", "NPZ member too large");
      auto bytes = std::make_shared<std::vector<std::byte>>(
          static_cast<size_t>(member.size));
      if (unzOpenCurrentFile(zip) != UNZ_OK)
        throw Error("ValueError", "Cannot open NPZ member");
      size_t done = 0;
      while (done < bytes->size()) {
        int n = unzReadCurrentFile(zip, bytes->data() + done,
                                   static_cast<unsigned>(std::min(
                                       bytes->size() - done, size_t(1 << 20))));
        if (n <= 0)
          throw Error("ValueError", "Truncated NPZ member");
        done += n;
      }
      if (unzCloseCurrentFile(zip) != UNZ_OK)
        throw Error("ValueError", "NPZ CRC mismatch");
      if (bytes->size() >= 6 && std::memcmp(bytes->data(), "\x93NUMPY", 6) == 0)
        out.emplace_back(key, decode_npy(bytes));
      else {
        // Original cache loading uses np.asarray(payload[key]); raw ZIP bytes
        // become a scalar fixed-width byte string, including trailing NULs.
        size_t width = std::max<size_t>(bytes->size(), 1);
        bytes->resize(width);
        out.emplace_back(key, make_array("|S" + std::to_string(width), {},
                                         false, std::move(*bytes)));
      }
    }
    unzClose(zip);
    return out;
  } catch (...) {
    unzClose(zip);
    throw;
  }
}
Cache load_cache(const fs::path &path) {
  return load_cache_selected(path, nullptr);
}
Cache load_cache_fields(const fs::path &path,
                        const std::set<std::string> &fields) {
  return load_cache_selected(path, &fields);
}
static void save_cache_impl(const fs::path &path, const Cache &input,
                            bool compressed, bool result) {
  Cache arrays;
  arrays.reserve(input.size());
  for (auto &[key, a] : input)
    arrays.emplace_back(key, contiguous_array(a));
  fs::path parent = path.parent_path();
  if (parent.empty())
    parent = ".";
  fs::create_directories(parent);
  bool directory = !result && path.extension() == ".npycache";
  if (directory && fs::exists(path))
    throw Error("FileExistsError",
                "Use a fresh source cache directory: " + path.string());
  std::string pattern =
      (parent / ("." + path.filename().string() + ".XXXXXX")).string();
  std::vector<char> name(pattern.begin(), pattern.end());
  name.push_back(0);
  if (directory) {
    if (!mkdtemp(name.data()))
      throw Error("OSError", "Cannot create cache staging directory");
  } else if (!result) {
    int fd = mkstemp(name.data());
    if (fd < 0)
      throw Error("OSError", "Cannot create cache staging file");
    close(fd);
  }
  Temp temporary{result ? fs::path{} : fs::path(name.data())};
  const auto &destination = result ? path : temporary.path;
  if (directory) {
    auto manifest = Value::object();
    manifest.set("version", Value::integer("1"));
    auto members = Value::object();
    for (size_t i = 0; i < arrays.size(); ++i) {
      auto file = filename(i);
      write_npy(temporary.path / file, arrays[i].second);
      members.set(arrays[i].first, Value::string(file));
    }
    manifest.set("arrays", members);
    std::ofstream file(temporary.path / "manifest.json");
    file << manifest.json() << '\n';
    file.close();
    if (!file)
      throw Error("OSError", "Cache manifest write failed");
  } else {
    zipFile zip = zipOpen64(destination.c_str(), APPEND_STATUS_CREATE);
    if (!zip)
      throw Error("OSError", "Cannot create NPZ archive");
    try {
      for (auto &[key, a] : arrays) {
        auto member = key + ".npy";
        zip_fileinfo info{};
        if (zipOpenNewFileInZip4_64(
                zip, member.c_str(), &info, nullptr, 0, nullptr, 0, nullptr,
                compressed ? Z_DEFLATED : 0,
                compressed ? Z_DEFAULT_COMPRESSION : 0, 0, -MAX_WBITS,
                DEF_MEM_LEVEL, Z_DEFAULT_STRATEGY, nullptr, 0, 0, 1u << 11,
                1) != ZIP_OK)
          throw Error("OSError", "Cannot create NPZ member");
        zip_bytes(zip, a.prefix.data(), a.prefix.size());
        zip_bytes(zip, a.data, a.nbytes);
        if (zipCloseFileInZip(zip) != ZIP_OK)
          throw Error("OSError", "Cannot finish NPZ member");
      }
      if (zipClose(zip, nullptr) != ZIP_OK) {
        zip = nullptr;
        throw Error("OSError", "Cannot finish NPZ archive");
      }
      zip = nullptr;
    } catch (...) {
      if (zip)
        zipClose(zip, nullptr);
      throw;
    }
  }
  if (!result) {
    fs::rename(temporary.path, path);
    temporary.path.clear();
  }
}
void save_cache(const fs::path &path, const Cache &arrays, bool compressed) {
  ProfileStage profile("cache_write_total");
  save_cache_impl(path, arrays, compressed, false);
}
void publish_result_npz(const fs::path &path, const Cache &arrays,
                        bool compressed) {
  ProfileStage profile("result_write");
  auto parent = path.parent_path();
  if (parent.empty())
    parent = ".";
  fs::create_directories(parent);
  unsigned char random[16];
  size_t done = 0;
  while (done < sizeof(random)) {
    auto n = getrandom(random + done, sizeof(random) - done, 0);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      throw Error("OSError", std::strerror(errno));
    }
    done += n;
  }
  static const char *hex = "0123456789abcdef";
  std::string token;
  for (auto b : random) {
    token += hex[b >> 4];
    token += hex[b & 15];
  }
  Temp temporary{parent /
                 ("." + path.filename().string() + "." + token + ".tmp")};
  int fd = open(temporary.path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC,
                0666);
  if (fd < 0) {
    temporary.path.clear();
    throw Error("OSError", std::strerror(errno));
  }
  close(fd);
  save_cache_impl(temporary.path, arrays, compressed, true);
  if (fs::exists(path)) {
    struct stat info{};
    if (stat(path.c_str(), &info) ||
        chmod(temporary.path.c_str(), info.st_mode & 07777))
      throw Error("OSError", std::strerror(errno));
  }
  fs::rename(temporary.path, path);
  temporary.path.clear();
}
void save_result_npz(const fs::path &path, const Cache &arrays,
                     bool compressed) {
  ProfileStage profile("result_write");
  save_cache_impl(path, arrays, compressed, true);
}
} // namespace umr
