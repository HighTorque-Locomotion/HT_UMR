#include "umr/warp_alignment.hpp"
#include <algorithm>
#include <array>
#include <c10/core/DeviceGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <openssl/sha.h>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>
namespace umr {
namespace {
template <class T> T symbol(void *h, const char *name) {
  auto p = dlsym(h, name);
  if (!p)
    throw std::runtime_error(std::string("Warp symbol: ") + dlerror());
  return reinterpret_cast<T>(p);
}
void *open_library(const std::filesystem::path &p) {
  auto h = dlopen(p.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!h)
    throw std::runtime_error(std::string("Warp library: ") + dlerror());
  return h;
}
std::string read(const std::filesystem::path &p) {
  std::ifstream in(p);
  if (!in)
    throw std::runtime_error("Warp source missing: " + p.string());
  return {std::istreambuf_iterator<char>(in), {}};
}
// ABI from Warp 1.19.0 native/array.h and builtin.h, pinned alongside sources.
struct Array {
  void *data;
  void *grad;
  int shape[4];
  int strides[4];
  uint16_t ndim;
  uint16_t flags;
};
struct Bounds {
  uint32_t shape[1];
  size_t size, coord_mult;
};
static_assert(sizeof(Array) == 56 && sizeof(Bounds) == 24);
Array view(const at::Tensor &t, int width) {
  if (!t.is_contiguous() || t.size(0) > std::numeric_limits<int>::max())
    throw std::runtime_error("Warp requires bounded contiguous arrays");
  return {t.data_ptr(),
          nullptr,
          {int(t.size(0)), 0, 0, 0},
          {int(t.element_size()) * width, 0, 0, 0},
          1,
          0};
}
std::mutex compiler_mutex;
std::string digest_bundle(const std::filesystem::path &bundle) {
  SHA256_CTX hash;
  SHA256_Init(&hash);
  std::vector<std::filesystem::path> paths;
  for (auto &entry :
       std::filesystem::recursive_directory_iterator(bundle / "native"))
    if (entry.is_regular_file())
      paths.push_back(entry.path());
  paths.push_back(bundle / "bin/warp.so");
  paths.push_back(bundle / "bin/warp-clang.so");
  std::sort(paths.begin(), paths.end());
  std::array<char, 65536> chunk;
  for (auto &path : paths) {
    auto name = std::filesystem::relative(path, bundle).string();
    SHA256_Update(&hash, name.data(), name.size());
    std::ifstream f(path, std::ios::binary);
    if (!f)
      throw std::runtime_error("Cannot fingerprint Warp bundle");
    while (f) {
      f.read(chunk.data(), chunk.size());
      SHA256_Update(&hash, chunk.data(), f.gcount());
    }
    if (!f.eof())
      throw std::runtime_error("Cannot read Warp bundle");
  }
  unsigned char bytes[SHA256_DIGEST_LENGTH];
  SHA256_Final(bytes, &hash);
  std::ostringstream out;
  for (auto c : bytes)
    out << std::hex << std::setw(2) << std::setfill('0') << int(c);
  return out.str();
}
std::string cache_key(const std::filesystem::path &bundle,
                      const std::string &source, bool cpu, int arch) {
  static std::map<std::string, std::string> bundles;
  auto path = std::filesystem::canonical(bundle).string();
  if (!bundles.contains(path))
    bundles[path] = digest_bundle(bundle);
  std::string host;
  if (cpu) {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
      if (line.starts_with("flags") || line.starts_with("model name")) {
        host += line;
        if (line.starts_with("flags"))
          break;
      }
  }
  auto text = bundles.at(path) + source + host + std::to_string(arch) +
              "warp1.19.0:release:cpuO2:gpuO3:fuse1:fast0:verify0:pch0:cpu-"
              "block1:gpu-block256:cpu-flags-native-inline9000-cold3000-slp4";
  unsigned char bytes[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char *>(text.data()), text.size(),
         bytes);
  std::ostringstream out;
  for (auto c : bytes)
    out << std::hex << std::setw(2) << std::setfill('0') << int(c);
  return out.str();
}
struct Artifact {
  std::filesystem::path path, temp;
  int lock = -1;
  Artifact(std::filesystem::path p)
      : path(std::move(p)),
        temp(path.string() + "." + std::to_string(getpid()) + ".tmp" +
             path.extension().string()) {
    lock = open((path.string() + ".lock").c_str(), O_CREAT | O_RDWR, 0600);
    if (lock < 0)
      throw std::runtime_error("Cannot open Warp cache lock");
    if (flock(lock, LOCK_EX)) {
      close(lock);
      lock = -1;
      throw std::runtime_error("Cannot lock Warp cache");
    }
  }
  ~Artifact() {
    std::error_code error;
    std::filesystem::remove(temp, error);
    if (lock >= 0) {
      flock(lock, LOCK_UN);
      close(lock);
    }
  }
  bool exists() const {
    return std::filesystem::is_regular_file(path) &&
           std::filesystem::file_size(path) > 0;
  }
  void publish() { std::filesystem::rename(temp, path); }
};
} // namespace
struct WarpAlignment::Impl {
  void *core = nullptr, *llvm = nullptr, *module = nullptr, *context = nullptr;
  at::Device device;
  std::string name;
  Impl(const std::filesystem::path &bundle,
       const std::filesystem::path &sources, const std::filesystem::path &cache,
       at::Device d)
      : device(d) {
    std::lock_guard lock(compiler_mutex);
    core = open_library(bundle / "bin/warp.so");
    if (symbol<int (*)(const char *)>(core, "wp_init")("1.19.0"))
      throw std::runtime_error("Warp initialization failed");
    std::filesystem::create_directories(cache);
    name = "umr_alignment_" + std::to_string(getpid()) + "_" +
           std::to_string(reinterpret_cast<uintptr_t>(this));
    auto include = (bundle / "native").string();
    if (device.is_cpu()) {
      llvm = open_library(bundle / "bin/warp-clang.so");
      if (!symbol<int (*)(void *)>(llvm, "wp_llvm_set_cpu_block_runtime")(
              symbol<void *(*)()>(core, "wp_cpu_block_runtime_get_api")()))
        throw std::runtime_error("Warp block runtime binding failed");
      auto path = sources / "alignment.cpp";
      auto src = read(path);
      Artifact artifact(cache / (cache_key(bundle, src, true, 0) + ".o"));
      auto object = artifact.path;
      const char *flags[] = {"-march=native", "-mllvm=-inline-threshold=9000",
                             "-mllvm=-inline-cold-callsite-threshold=3000",
                             "-mllvm=-slp-recursion-max-depth=4", nullptr};
      auto compile =
          symbol<int (*)(const char *, const char *, const char *, const char *,
                         bool, bool, bool, bool, const char **, int, bool, bool,
                         const char *, int)>(llvm, "wp_compile_cpp");
      if (!artifact.exists()) {
        if (compile(src.c_str(), path.c_str(), include.c_str(),
                    artifact.temp.c_str(), false, false, true, true, flags, 2,
                    false, false, nullptr, 1))
          throw std::runtime_error("Warp CPU compilation failed");
        artifact.publish();
      }
      if (symbol<int (*)(const char *, const char *, bool)>(
              llvm, "wp_load_obj")(object.c_str(), name.c_str(), false))
        throw std::runtime_error("Warp object load failed");
    } else if (device.is_cuda()) {
      c10::DeviceGuard guard(device);
      auto initialize = at::empty({1}, at::TensorOptions().device(device));
      context = symbol<void *(*)()>(core, "wp_cuda_context_get_current")();
      int arch =
          symbol<int (*)(int)>(core, "wp_cuda_device_get_arch")(device.index());
      auto path = sources / "alignment.cu";
      auto src = read(path);
      Artifact artifact(cache /
                        (cache_key(bundle, src, false, arch) + ".cubin"));
      auto object = artifact.path;
      auto compile = symbol<size_t (*)(
          const char *, const char *, int, const char *, const char *, int,
          const char **, bool, int, bool, bool, bool, bool, bool, bool, bool,
          const char *, const char *, size_t, char **, size_t *, int *)>(
          core, "wp_cuda_compile_program");
      if (!artifact.exists()) {
        if (compile(src.c_str(), "alignment.cu", arch, "", include.c_str(), 0,
                    nullptr, false, 3, false, false, false, true, false, false,
                    false, artifact.temp.c_str(), nullptr, 0, nullptr, nullptr,
                    nullptr))
          throw std::runtime_error("Warp CUDA compilation failed");
        artifact.publish();
      }
      module = symbol<void *(*)(void *, const char *)>(
          core, "wp_cuda_load_module")(context, object.c_str());
      if (!module)
        throw std::runtime_error("Warp CUDA module load failed");
    } else
      throw std::runtime_error("Warp alignment supports CPU or CUDA");
  }
  ~Impl() {
    if (module)
      symbol<void (*)(void *, void *)>(core, "wp_cuda_unload_module")(context,
                                                                      module);
    if (llvm)
      symbol<int (*)(const char *)>(llvm, "wp_unload_obj")(name.c_str());
    // Warp's runtime owns process-global function pointers; libraries must stay
    // loaded.
  }
  void launch(const std::string &kernel, int64_t n, std::vector<Array> args) {
    if (!n)
      return;
    Bounds bounds{{uint32_t(n)}, size_t(n), 1};
    if (device.is_cpu()) {
      auto fn = symbol<uint64_t (*)(const char *, const char *)>(
          llvm, "wp_lookup")(name.c_str(), (kernel + "_cpu_forward").c_str());
      if (!fn)
        throw std::runtime_error("Warp CPU kernel unavailable");
      reinterpret_cast<void (*)(Bounds *, Array *)>(fn)(&bounds, args.data());
    } else {
      c10::DeviceGuard guard(device);
      auto fn = symbol<void *(*)(void *, void *, const char *)>(
          core, "wp_cuda_get_kernel")(
          context, module, (kernel + "_cuda_kernel_forward").c_str());
      if (!fn)
        throw std::runtime_error("Warp CUDA kernel unavailable");
      std::vector<void *> params{&bounds};
      for (auto &a : args)
        params.push_back(&a);
      auto stream = c10::impl::VirtualGuardImpl(device.type())
                        .getStream(device)
                        .native_handle();
      auto rc = symbol<size_t (*)(void *, void *, size_t, int, int, int, int,
                                  int, void **, void *, const void *)>(
          core, "wp_cuda_launch_kernel")(context, fn, n, 0, 256, 1, 1, 0,
                                         params.data(), stream, nullptr);
      if (rc)
        throw std::runtime_error("Warp CUDA launch failed");
    }
  }
  void validate(at::Tensor a, at::Tensor b) {
    TORCH_CHECK(a.device() == device && b.device() == device &&
                    a.scalar_type() == at::kFloat &&
                    b.scalar_type() == at::kFloat && a.dim() == 2 &&
                    a.size(1) == 3 && a.sizes() == b.sizes(),
                "Warp alignment expects matching float32 Nx3 tensors on "
                "configured device");
  }
};
WarpAlignment::WarpAlignment(const std::filesystem::path &bundle,
                             const std::filesystem::path &sources,
                             const std::filesystem::path &cache,
                             at::Device device)
    : impl_(std::make_unique<Impl>(bundle, sources, cache, device)) {}
WarpAlignment::~WarpAlignment() = default;
at::Tensor WarpAlignment::rodrigues(at::Tensor a, at::Tensor b) {
  impl_->validate(a, b);
  a = a.contiguous();
  b = b.contiguous();
  auto out = at::zeros({a.size(0), 3, 3}, a.options());
  impl_->launch(
      "_create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55",
      a.size(0), {view(a, 3), view(b, 3), view(out, 9)});
  return out;
}
std::pair<at::Tensor, at::Tensor> WarpAlignment::raw_align(at::Tensor a,
                                                           at::Tensor b,
                                                           at::Tensor offsets,
                                                           at::Tensor counts) {
  impl_->validate(a, b);
  TORCH_CHECK(offsets.device() == a.device() && counts.device() == a.device() &&
                  offsets.scalar_type() == at::kInt &&
                  counts.scalar_type() == at::kInt && offsets.dim() == 1 &&
                  offsets.sizes() == counts.sizes(),
              "Warp ragged indices must be matching int32 vectors");
  TORCH_CHECK(((offsets >= 0) & (counts >= 0) &
               (offsets.to(at::kLong) + counts.to(at::kLong) <= a.size(0)))
                  .all()
                  .item<bool>(),
              "Warp ragged ranges exceed input");
  a = a.contiguous();
  b = b.contiguous();
  offsets = offsets.contiguous();
  counts = counts.contiguous();
  auto cov = at::zeros({offsets.size(0), 3, 3}, a.options()),
       out = at::zeros_like(cov);
  impl_->launch(
      "_create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3",
      offsets.size(0),
      {view(a, 3), view(b, 3), view(offsets, 1), view(counts, 1),
       view(cov, 9)});
  impl_->launch("_create_newton_schulz_auto_kernel__locals__compute_rotations_"
                "auto_b14028df",
                offsets.size(0), {view(cov, 9), view(out, 9)});
  return {cov, out};
}
} // namespace umr
