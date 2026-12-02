#include "umr/training_checkpoint.hpp"
#include "umr/smplx.hpp"
#include <bit>
#include <cstring>
#include <minizip/zip.h>
namespace umr {
namespace {
struct Record {
  std::string name;
  std::vector<char> bytes;
};
class Pickler {
public:
  std::vector<char> data;
  std::vector<Record> storages;
  void byte(unsigned v) { data.push_back(char(v)); }
  void raw(const std::string &v) {
    data.insert(data.end(), v.begin(), v.end());
  }
  void little(uint64_t v, int n) {
    for (int i = 0; i < n; ++i)
      byte((v >> (8 * i)) & 255);
  }
  void global(const char *module, const char *name) {
    byte('c');
    raw(module);
    byte('\n');
    raw(name);
    byte('\n');
  }
  void integer(int64_t v) {
    if (v >= 0 && v < 256) {
      byte('K');
      byte(v);
    } else if (v >= 0 && v < 65536) {
      byte('M');
      little(v, 2);
    } else if (v >= INT32_MIN && v <= INT32_MAX) {
      byte('J');
      little(v, 4);
    } else {
      byte(0x8a);
      byte(8);
      little(v, 8);
    }
  }
  void floating(double v) {
    byte('G');
    auto bits = std::bit_cast<uint64_t>(v);
    for (int i = 7; i >= 0; --i)
      byte((bits >> (8 * i)) & 255);
  }
  void boolean(bool v) { byte(v ? 0x88 : 0x89); }
  void unicode(const std::string &v) {
    byte('X');
    little(v.size(), 4);
    raw(v);
  }
  void bytes(const void *p, size_t n) {
    byte('B');
    little(n, 4);
    auto *b = static_cast<const char *>(p);
    data.insert(data.end(), b, b + n);
  }
  void tuple(const std::vector<int64_t> &values) {
    byte('(');
    for (auto v : values)
      integer(v);
    byte('t');
  }
  void empty_ordered() {
    global("collections", "OrderedDict");
    byte(')');
    byte('R');
  }
  void value(const Value &v) {
    switch (v.kind) {
    case Value::Kind::Null:
      byte('N');
      break;
    case Value::Kind::Bool:
      boolean(v.boolean);
      break;
    case Value::Kind::Integer:
      integer(std::stoll(v.text));
      break;
    case Value::Kind::Float:
      floating(v.real);
      break;
    case Value::Kind::String:
      unicode(v.text);
      break;
    case Value::Kind::Binary:
      throw Error("TypeError", "Binary Value is reserved for viewer transport");
    case Value::Kind::Array:
      byte(']');
      byte('(');
      for (auto &x : v.items)
        value(x);
      byte('e');
      break;
    case Value::Kind::Object:
      byte('(');
      for (auto &[k, x] : v.entries) {
        unicode(k);
        value(x);
      }
      byte('d');
      break;
    }
  }
  void tensor(at::Tensor tensor) {
    auto cpu = tensor.detach().cpu().contiguous();
    const char *type = cpu.scalar_type() == at::kFloat    ? "FloatStorage"
                       : cpu.scalar_type() == at::kDouble ? "DoubleStorage"
                       : cpu.scalar_type() == at::kLong   ? "LongStorage"
                       : cpu.scalar_type() == at::kInt    ? "IntStorage"
                                                          : nullptr;
    if (!type)
      throw Error("ValueError", "Unsupported checkpoint tensor dtype");
    std::string key = std::to_string(storages.size());
    Record record{"data/" + key,
                  std::vector<char>(cpu.numel() * cpu.element_size())};
    std::memcpy(record.bytes.data(), cpu.const_data_ptr(), record.bytes.size());
    storages.push_back(std::move(record));
    global("torch._utils", "_rebuild_tensor_v2");
    byte('(');
    byte('(');
    unicode("storage");
    global("torch", type);
    unicode(key);
    unicode(tensor.device().str());
    integer(cpu.numel());
    byte('t');
    byte('Q');
    integer(0);
    tuple(cpu.sizes().vec());
    tuple(cpu.strides().vec());
    boolean(false);
    empty_ordered();
    byte('t');
    byte('R');
  }
  void numpy(at::Tensor tensor) {
    auto a = tensor_array(tensor.cpu().contiguous());
    global("numpy.core.multiarray", "_reconstruct");
    global("numpy", "ndarray");
    integer(0);
    byte(0x85);
    bytes("b", 1);
    byte(0x87);
    byte('R');
    byte('(');
    integer(1);
    tuple(tensor.sizes().vec());
    global("numpy", "dtype");
    unicode(a.dtype.substr(1));
    boolean(false);
    boolean(true);
    byte(0x87);
    byte('R');
    byte('(');
    integer(3);
    unicode(a.dtype.substr(0, 1));
    byte('N');
    byte('N');
    byte('N');
    integer(-1);
    integer(-1);
    integer(0);
    byte('t');
    byte('b');
    boolean(false);
    bytes(a.data, a.nbytes);
    byte('t');
    byte('b');
  }
};
void model_state(Pickler &p, torch::nn::Module &module,
                 const std::string &prefix) {
  for (auto &v : module.named_parameters(false)) {
    p.unicode(prefix + v.key());
    p.tensor(v.value());
  }
  for (auto &v : module.named_buffers(false)) {
    p.unicode(prefix + v.key());
    p.tensor(v.value());
  }
  for (auto &child : module.named_children())
    model_state(p, *child.value(), prefix + child.key() + ".");
}
void model_metadata(Pickler &p, torch::nn::Module &module,
                    const std::string &prefix) {
  p.unicode(prefix);
  p.byte('(');
  p.unicode("version");
  p.integer(dynamic_cast<torch::nn::BatchNorm1dImpl *>(&module) ? 2 : 1);
  p.byte('d');
  for (auto &child : module.named_children())
    model_metadata(p, *child.value(),
                   prefix.empty() ? child.key() : prefix + "." + child.key());
}
void record(zipFile zip, const std::string &name, const void *data,
            size_t size) {
  zip_fileinfo info{};
  if (zipOpenNewFileInZip64(zip, name.c_str(), &info, nullptr, 0, nullptr, 0,
                            nullptr, 0, 0, 1) != ZIP_OK)
    throw Error("OSError", "Checkpoint ZIP record creation failed");
  auto *p = static_cast<const char *>(data);
  while (size) {
    unsigned n = std::min(size, size_t(1 << 20));
    if (zipWriteInFileInZip(zip, p, n) != ZIP_OK)
      throw Error("OSError", "Checkpoint ZIP write failed");
    p += n;
    size -= n;
  }
  if (zipCloseFileInZip(zip) != ZIP_OK)
    throw Error("OSError", "Checkpoint ZIP record close failed");
}
} // namespace
void save_training_checkpoint(const std::filesystem::path &path,
                              CorrespondenceModel &model,
                              const CorrespondenceAdamW &optimizer,
                              const Value &args,
                              const std::vector<std::string> &names,
                              at::Tensor sorted, at::Tensor edges,
                              int64_t epoch, double lr) {
  auto number = [&](const char *key) {
    auto *v = args.find(key);
    return v->kind == Value::Kind::Float ? v->real : std::stod(v->text);
  };
  bool scheduler = args.find("lr_scheduler")->text == "cosine";
  Pickler p;
  p.byte(0x80);
  p.byte(3);
  p.byte('(');
  p.unicode("model");
  p.empty_ordered();
  p.byte('(');
  model_state(p, *model, "");
  p.byte('u');
  p.byte('(');
  p.unicode("_metadata");
  p.empty_ordered();
  p.byte('(');
  model_metadata(p, *model, "");
  p.byte('u');
  p.byte('d');
  p.byte('b');
  p.unicode("optimizer");
  p.byte('(');
  p.unicode("state");
  p.byte('(');
  for (size_t i = 0; i < optimizer.state().size(); ++i) {
    auto &state = optimizer.state()[i];
    if (!state.step.defined())
      continue;
    p.integer(i);
    p.byte('(');
    p.unicode("step");
    p.tensor(state.step);
    p.unicode("exp_avg");
    p.tensor(state.average);
    p.unicode("exp_avg_sq");
    p.tensor(state.squared_average);
    p.byte('d');
  }
  p.byte('d');
  p.unicode("param_groups");
  p.byte(']');
  p.byte('(');
  p.unicode("lr");
  p.floating(lr);
  p.unicode("betas");
  p.floating(.9);
  p.floating(.999);
  p.byte(0x86);
  p.unicode("eps");
  p.floating(1e-8);
  p.unicode("weight_decay");
  p.floating(1e-4);
  for (auto key : {"amsgrad", "maximize", "foreach", "capturable",
                   "differentiable", "fused"}) {
    p.unicode(key);
    if (std::string(key) == "foreach" || std::string(key) == "fused")
      p.byte('N');
    else
      p.boolean(false);
  }
  p.unicode("decoupled_weight_decay");
  p.boolean(true);
  if (scheduler) {
    p.unicode("initial_lr");
    p.floating(number("lr"));
  }
  p.unicode("params");
  p.byte(']');
  p.byte('(');
  for (size_t i = 0; i < model->parameters().size(); ++i)
    p.integer(i);
  p.byte('e');
  p.byte('d');
  p.byte('a');
  p.byte('d');
  p.unicode("scheduler");
  if (!scheduler)
    p.byte('N');
  else {
    p.byte('(');
    p.unicode("T_max");
    p.integer(number("epochs"));
    p.unicode("eta_min");
    p.floating(number("min_lr"));
    p.unicode("base_lrs");
    p.byte(']');
    p.floating(number("lr"));
    p.byte('a');
    p.unicode("last_epoch");
    p.integer(epoch);
    p.unicode("_step_count");
    p.integer(epoch + 1);
    p.unicode("_is_initial");
    p.boolean(false);
    p.unicode("_get_lr_called_within_step");
    p.boolean(false);
    p.unicode("_last_lr");
    p.byte(']');
    p.floating(lr);
    p.byte('a');
    p.byte('d');
  }
  p.unicode("epoch");
  p.integer(epoch);
  p.unicode("names");
  p.byte(']');
  p.byte('(');
  for (auto &name : names)
    p.unicode(name);
  p.byte('e');
  p.unicode("args");
  p.byte('(');
  for (auto &[key, value] : args.entries) {
    p.unicode(key);
    if (key == "data" || key == "out_dir") {
      p.global("pathlib", "PosixPath");
      p.unicode(value.text);
      p.byte(0x85);
      p.byte('R');
    } else
      p.value(value);
  }
  p.byte('d');
  p.unicode("template_sort_index");
  p.numpy(sorted.to(at::kInt));
  p.unicode("template_edge_index");
  p.numpy(edges.to(at::kLong));
  p.unicode("training_mode");
  p.unicode(args.find("fixed_template")->truth() || number("batch_size") == 1
                ? "robot2smpl_only"
                : "all_samples");
  p.byte('d');
  p.byte('.');
  auto parent = path.parent_path();
  if (!parent.empty())
    std::filesystem::create_directories(parent);
  zipFile zip = zipOpen64(path.c_str(), APPEND_STATUS_CREATE);
  if (!zip)
    throw Error("OSError", "Could not open training checkpoint");
  try {
    auto prefix = path.stem().string() + "/";
    record(zip, prefix + "data.pkl", p.data.data(), p.data.size());
    record(zip, prefix + "byteorder", "little", 6);
    for (auto &storage : p.storages)
      record(zip, prefix + storage.name, storage.bytes.data(),
             storage.bytes.size());
    record(zip, prefix + "version", "3\n", 2);
    if (zipClose(zip, nullptr) != ZIP_OK) {
      zip = nullptr;
      throw Error("OSError", "Checkpoint ZIP close failed");
    }
    zip = nullptr;
  } catch (...) {
    if (zip)
      zipClose(zip, nullptr);
    throw;
  }
}
} // namespace umr
