#include "umr/motion.hpp"
#include "umr/python_string.hpp"
#include "umr/joblib_compression.hpp"
#include "umr/pickle.hpp"
#include "umr/value.hpp"
#include "umr/unicode.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <limits>
#include <stdexcept>
#include <regex>
#include <set>
#include <cstdlib>
#include <cmath>
namespace umr {
namespace {
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

// NumPy/Python float syntax differs from C strtod (notably hexadecimal).
double collection_float(const std::string &input) {
  static const std::regex syntax(R"(^[\t\n\v\f\r ]*[+-]?(?:(?:[0-9](?:_?[0-9])*(?:\.(?:[0-9](?:_?[0-9])*)?)?|\.[0-9](?:_?[0-9])*)(?:[eE][+-]?[0-9](?:_?[0-9])*)?|inf(?:inity)?|nan)[\t\n\v\f\r ]*$)", std::regex::icase);
  if (!std::regex_match(input, syntax))
    throw Error("ValueError", "could not convert string to float: " + input);
  auto clean = input;
  clean.erase(std::remove(clean.begin(), clean.end(), '_'), clean.end());
  return std::strtod(clean.c_str(), nullptr); // overflow is infinity, not an exception
}
struct ContainerGuard {
  std::set<const PickleValue *> &ancestors;
  const PickleValue *value;
  ContainerGuard(std::set<const PickleValue *> &seen, const Pickle &p)
      : ancestors(seen), value(p.get()) {
    if (seen.size() >= 64 || !seen.insert(value).second)
      throw Error("ValueError", "setting an array element with a sequence: recursive or overdeep container");
  }
  ~ContainerGuard() { ancestors.erase(value); }
};
// Raw Pickle/Joblib collections already contain the canonical sequence fields.
// Do not apply NPZ aliases here: the original Python collection loader returns
// each dictionary unchanged and its numerical path reads pose_aa/trans_orig/beta.
at::Tensor collection_tensor_impl(const Pickle &value, std::set<const PickleValue *> &seen) {
  if (!value)
    throw Error("KeyError", "pose_aa");
  if (value->array)
    return array_tensor(*value->array).to(at::kFloat);
  using K = PickleValue::Kind;
  if (value->kind == K::List || value->kind == K::Tuple) {
    ContainerGuard guard(seen, value);
    std::vector<at::Tensor> rows;
    for (const auto &item : value->items)
      rows.push_back(collection_tensor_impl(item, seen));
    if (rows.empty()) return at::empty({0}, at::kFloat);
    return at::stack(rows);
  }
  double scalar;
  if (value->kind == K::Float) scalar = value->real;
  else if (value->kind == K::Integer) scalar = double(value->integer);
  else if (value->kind == K::Bool) scalar = value->boolean ? 1. : 0.;
  else if (value->kind == K::Null) scalar = std::numeric_limits<double>::quiet_NaN();
  else if (value->kind == K::String || value->kind == K::Bytes || value->kind == K::BigInteger) {
    scalar = collection_float(value->text);
  } else throw Error("TypeError", "Motion collection numeric field is not an array or scalar");
  return at::scalar_tensor(scalar, at::kFloat);
}
at::Tensor collection_tensor(const Pickle &value) {
  std::set<const PickleValue *> seen;
  return collection_tensor_impl(value, seen);
}
double collection_number(const Pickle &value, double fallback) {
  if (!value) return fallback;
  using K = PickleValue::Kind;
  if (value->array) {
    auto tensor = array_tensor(*value->array);
    if (tensor.numel() != 1)
      throw Error("TypeError", "only length-1 arrays can be converted to Python scalars");
    return tensor.item<double>();
  }
  if (value->kind == K::Float) return value->real;
  if (value->kind == K::Integer) return double(value->integer);
  if (value->kind == K::Bool) return value->boolean ? 1. : 0.;
  if (value->kind == K::String || value->kind == K::Bytes || value->kind == K::BigInteger) {
    return collection_float(value->text);
  }
  throw Error("TypeError", "Motion scalar must be a real number or string");
}
int64_t collection_integer(const Pickle &value) {
  using K = PickleValue::Kind;
  if (value->kind == K::Integer) return value->integer;
  if (value->kind == K::Bool) return value->boolean;
  if (value->kind == K::String || value->kind == K::Bytes || value->kind == K::BigInteger) {
    static const std::regex syntax(R"(^[\t\n\v\f\r ]*[+-]?[0-9](?:_?[0-9])*[\t\n\v\f\r ]*$)");
    if (!std::regex_match(value->text, syntax)) throw Error("ValueError", "invalid literal for int() in num_frames");
    auto clean=value->text;
    clean.erase(std::remove(clean.begin(),clean.end(),'_'),clean.end());
    try { return std::stoll(clean); }
    catch (const std::out_of_range &) { throw Error("OverflowError", "num_frames exceeds native frame index range"); }
  }
  double number=collection_number(value,0);
  if (std::isnan(number)) throw Error("ValueError", "cannot convert float NaN to integer");
  if (!std::isfinite(number)) throw Error("OverflowError", "cannot convert float infinity to integer");
  if (number < -9223372036854775808.0 || number >= 9223372036854775808.0)
    throw Error("OverflowError", "num_frames exceeds native frame index range");
  return static_cast<int64_t>(number);
}
Pickle read_motion_collection(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw Error("FileNotFoundError", path.string());
  std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  std::vector<std::byte> data(bytes.size());
  std::memcpy(data.data(), bytes.data(), bytes.size());
  // Python first tries an outer zlib envelope, then joblib performs its own
  // codec detection. Two layers are needed for zlib(joblib-compressed-data).
  const bool outer_zlib = data.size() >= 2 &&
      (std::to_integer<unsigned>(data[0]) & 15) == 8 &&
      ((std::to_integer<unsigned>(data[0]) << 8) + std::to_integer<unsigned>(data[1])) % 31 == 0;
  if (outer_zlib) data = decompress_joblib(std::move(data));
  auto result = decode_pickle(decompress_joblib(std::move(data)));
  if (result->kind != PickleValue::Kind::Dict)
    throw Error("AttributeError", "Motion collection object has no attribute 'keys'");
  return result;
}
Value collection_metadata_impl(const Pickle &p, std::set<const PickleValue *> &seen) {
  using K = PickleValue::Kind;
  if (p->kind == K::String) return Value::string(p->text);
  if (p->kind == K::Integer) return Value::integer(std::to_string(p->integer));
  if (p->kind == K::Float) return Value::floating(p->real);
  if (p->kind == K::Bool) return Value::logical(p->boolean);
  if (p->kind == K::Null) return {};
  if (p->kind == K::List || p->kind == K::Tuple) {
    ContainerGuard guard(seen, p);
    auto result = Value::array();
    for (const auto &v : p->items) result.items.push_back(collection_metadata_impl(v, seen));
    return result;
  }
  throw Error("TypeError", "Unsupported serialized source metadata value");
}
Value collection_metadata(const Pickle &p) {
  std::set<const PickleValue *> seen;
  return collection_metadata_impl(p, seen);
}
SmplMotion collection_motion(const Pickle &sequence,
                             const std::filesystem::path &path) {
  if (!sequence || sequence->kind != PickleValue::Kind::Dict)
    throw Error("TypeError", "Motion collection sequence must be a dictionary");
  auto text = [&](const char *key, const char *fallback) {
    auto value = sequence->find(key);
    return value ? pickle_string(value) : std::string(fallback);
  };
  SmplMotion out;
  out.source_format = text("source_format", "compressed_smpl_joblib");
  if (out.source_format.starts_with("soma") || out.source_format.starts_with("nr_fbx")) {
    const auto count_value = sequence->find("num_frames");
    if (!count_value) throw Error("KeyError", "num_frames");
    const int64_t count = collection_integer(count_value);
    out.frame_count = count;
    out.pose = at::empty({count, 0}, at::kFloat);
    out.translation = at::zeros({count, 3}, at::kFloat);
    out.betas = at::zeros({10}, at::kFloat);
    out.fps = collection_number(sequence->find("fps"), 30.);
    out.gender = lower(text("gender", "neutral"));
    out.source_file = text("source_file", path.string().c_str());
    out.output_up = lower(text("output_up", "z"));
    out.human_scale = collection_number(sequence->find("human_scale"), 1.);
    out.scale_mode = text("human_scale_mode", "off");
    if (out.source_format.starts_with("nr_fbx")) {
      out.model_type = "nr_fbx";
      out.nr_sequence = std::make_shared<NrSequence>();
      for (const char *key : {"nr_root", "nr_fbx_path", "nr_bvh_path"})
        if (!sequence->find(key)) throw Error("KeyError", key);
      out.nr_sequence->root = text("nr_root", "");
      out.nr_sequence->fbx_path = text("nr_fbx_path", "");
      out.nr_sequence->bvh_path = text("nr_bvh_path", "");
    } else {
      out.model_type = "soma";
      out.soma_sequence = std::make_shared<SomaRaw>();
      out.soma_sequence->metadata = Value::object();
      for (const auto &[key, value] : sequence->entries) {
        if (value->array) out.soma_sequence->arrays.emplace_back(key->text, *value->array);
        else out.soma_sequence->metadata.set(key->text, collection_metadata(value));
      }
    }
    return out;
  }
  out.pose = collection_tensor(sequence->find("pose_aa"));
  if (out.pose.dim() == 0)
    throw Error("TypeError", "len() of unsized motion pose array");
  if (auto count = sequence->find("num_frames")) out.frame_count = collection_integer(count);
  out.translation_defaulted = !sequence->find("trans_orig");
  out.translation = sequence->find("trans_orig")
      ? collection_tensor(sequence->find("trans_orig"))
      : at::zeros({out.pose.size(0), 3}, at::kFloat);
  out.betas = sequence->find("beta")
      ? collection_tensor(sequence->find("beta")).reshape({-1})
      : at::zeros({10}, at::kFloat);
  out.gender = lower(text("gender", "neutral"));
  out.output_up = lower(text("output_up", "z"));
  out.scale_mode = text("human_scale_mode", "off");
  out.fps = collection_number(sequence->find("fps"), 30.);
  out.human_scale = collection_number(sequence->find("human_scale"), 1.);
  out.source_file = text("source_file", path.string().c_str());
  return out;
}
// NumPy asarray(key): tuples become rectangular arrays; scalar keys retain
// scalar shape and their inferred dtype. Object data remains a native pickle.
Array collection_object_key(const std::vector<Pickle> &items,
                            const std::vector<size_t> &shape) {
  std::vector<std::byte> data;
  auto raw = [&](const std::string &s) {
    for (unsigned char c : s) data.push_back(std::byte(c));
  };
  auto byte = [&](unsigned c) { data.push_back(std::byte(c)); };
  auto u32 = [&](size_t v) { for (int i=0;i<4;++i) byte((v>>(i*8))&255); };
  auto str = [&](const std::string &s) { byte('X'); u32(s.size()); raw(s); };
  byte(0x80); byte(3);
  raw("cnumpy.core.multiarray\n_reconstruct\ncnumpy\nndarray\nK\0");
  // K\0 cannot be included through a NUL-terminated literal.
  // The prefix above ends at K; supply its integer argument explicitly.
  byte(0); byte(0x85); byte('C'); byte(1); byte('b'); byte(0x87); byte('R');
  byte('('); byte('K'); byte(1); byte('(');
  for (size_t n : shape) { byte('J'); u32(n); }
  byte('t'); raw("cnumpy\ndtype\n"); str("O8");
  byte(0x89); byte(0x88); byte(0x87); byte('R');
  byte('('); byte('K'); byte(3); str("|"); raw("NNN");
  byte('J'); u32(uint32_t(-1)); byte('J'); u32(uint32_t(-1));
  byte('K'); byte(63); byte('t'); byte('b'); byte(0x89); byte(']'); byte('(');
  using K = PickleValue::Kind;
  for (const auto &p : items) {
    if (p->kind == K::Null) byte('N');
    else if (p->kind == K::String) str(p->text);
    else if (p->kind == K::Bytes) { byte('B'); u32(p->text.size()); raw(p->text); }
    else if (p->kind == K::Integer || p->kind == K::BigInteger) {
      byte('L'); raw(p->kind == K::Integer ? std::to_string(p->integer) : p->text); raw("L\n");
    } else if (p->kind == K::Bool) byte(p->boolean ? 0x88 : 0x89);
    else if (p->kind == K::Float) {
      byte('G'); uint64_t bits; std::memcpy(&bits, &p->real, 8);
      for (int i=7;i>=0;--i) byte((bits>>(i*8))&255);
    } else throw Error("TypeError", "Unsupported object sequence key scalar");
  }
  byte('e'); byte('t'); byte('b'); byte('.');
  return make_array("|O", shape, false, std::move(data));
}
Array collection_key(const Pickle &key) {
  using K = PickleValue::Kind;
  if (key->array) return *key->array;
  std::vector<Pickle> flat;
  std::set<const PickleValue *> ancestors;
  std::function<std::vector<size_t>(const Pickle &)> flatten = [&](const Pickle &p) {
    if (p->kind != K::Tuple) { flat.push_back(p); return std::vector<size_t>{}; }
    ContainerGuard guard(ancestors, p);
    std::vector<size_t> child;
    for (size_t i=0;i<p->items.size();++i) {
      auto current = flatten(p->items[i]);
      if (i && current != child) throw Error("ValueError", "setting an array element with a sequence: inhomogeneous key shape");
      child = current;
    }
    child.insert(child.begin(), p->items.size());
    return child;
  };
  const auto shape = flatten(key);
  bool object=false, floating=flat.empty(), integer=false, unsigned_integer=false;
  bool negative=false, unicode=false, bytes=false;
  size_t width=0;
  for (const auto &p : flat) {
    if (p->kind == K::Null) object=true;
    else if (p->kind == K::BigInteger) {
      try { if (p->text[0]=='-') object=true; else { (void)std::stoull(p->text); unsigned_integer=true; } }
      catch (...) { object=true; }
    } else if (p->kind == K::Integer) { integer=true; negative |= p->integer<0; }
    else if (p->kind == K::Float) floating=true;
    else if (p->kind == K::String) { unicode=true; width=std::max(width, unicode_scalar(p->text).itemsize/4); }
    else if (p->kind == K::Bytes) { bytes=true; width=std::max(width, p->text.size()); }
    else if (p->kind != K::Bool) throw Error("TypeError", "Unsupported sequence key scalar");
  }
  if (object) return collection_object_key(flat, shape);
  floating |= unsigned_integer && integer;
  if (unicode || bytes) {
    for (const auto &p : flat) {
      if (p->kind == K::Float) width=std::max(width,size_t(32));
      if (p->kind == K::Integer) width=std::max(width,size_t(21));
      if (p->kind == K::BigInteger) width=std::max(width,size_t(20));
      if (p->kind == K::Bool) width=std::max(width,size_t(5));
    }
    width=std::max(width,size_t(1));
    std::vector<std::byte> data(flat.size()*width*(unicode?4:1));
    for (size_t i=0;i<flat.size();++i) {
      auto &p=flat[i];
      auto text=(p->kind==K::String || p->kind==K::Bytes)?p->text:pickle_string(p);
      if (unicode) {
        if (p->kind==K::Bytes && std::any_of(text.begin(),text.end(),[](unsigned char c){return c>127;}))
          throw Error("UnicodeDecodeError", "ascii codec cannot decode byte in sequence key");
        auto value=unicode_scalar(text);
        std::memcpy(data.data()+i*width*4,value.data,value.nbytes);
      } else std::memcpy(data.data()+i*width,text.data(),text.size());
    }
    return make_array(std::string(unicode?"<U":"|S")+std::to_string(width),shape,false,std::move(data));
  }
  const auto dtype=floating?"<f8":unsigned_integer?"<u8":integer?"<i8":"|b1";
  const size_t size=std::string(dtype)=="|b1"?1:8;
  std::vector<std::byte> data(flat.size()*size);
  for (size_t i=0;i<flat.size();++i) {
    const auto &p=flat[i];
    if (floating) {
      double v=p->kind==K::Float?p->real:p->kind==K::BigInteger?collection_float(p->text):p->kind==K::Bool?double(p->boolean):double(p->integer);
      std::memcpy(data.data()+i*size,&v,size);
    } else if (unsigned_integer) {
      uint64_t v=p->kind==K::BigInteger?std::stoull(p->text):p->kind==K::Bool?uint64_t(p->boolean):uint64_t(p->integer);
      std::memcpy(data.data()+i*size,&v,size);
    } else if (integer) {
      int64_t v=p->kind==K::Bool?int64_t(p->boolean):p->integer;
      std::memcpy(data.data()+i*size,&v,size);
    } else data[i]=std::byte(p->boolean);
  }
  return make_array(dtype,shape,false,std::move(data));
}
std::pair<std::string, SmplMotion> select_collection_motion(
    const std::filesystem::path &path, const std::string &key, int64_t index) {
  const auto collection = read_motion_collection(path);
  const auto &entries = collection->entries; // decoder preserves insertion order
  const std::pair<Pickle, Pickle> *chosen = nullptr;
  if (!key.empty()) {
    for (const auto &entry : entries)
      if (entry.first->kind == PickleValue::Kind::String && entry.first->text == key) {
        chosen = &entry; break;
      }
    if (!chosen) {
      std::string first;
      for (size_t i = 0; i < std::min(size_t(8), entries.size()); ++i) {
        if (entries[i].first->kind != PickleValue::Kind::String)
          throw Error("TypeError", "sequence item: expected str instance");
        if (i) first += ", ";
        first += entries[i].first->text;
      }
      throw Error("KeyError", "Sequence key '" + key + "' not found. First keys: " + first);
    }
  } else {
    if (index < 0 || size_t(index) >= entries.size())
      throw Error("IndexError", "seq_index=" + std::to_string(index) +
                  " outside [0, " + std::to_string(entries.size()) + ")");
    chosen = &entries[size_t(index)];
  }
  auto motion = collection_motion(chosen->second, path);
  const auto &k = chosen->first;
  motion.sequence_key_value = collection_key(k);
  return {pickle_string(k), std::move(motion)};
}

} // namespace
int64_t motion_frame_count(const SmplMotion &motion) {
  return motion.frame_count ? *motion.frame_count : motion.pose.size(0);
}
Array motion_sequence_key(const SmplMotion &motion, const std::string &display) {
  return motion.sequence_key_value ? *motion.sequence_key_value : unicode_scalar(display);
}
SmplMotion load_smpl_motion(const std::filesystem::path &path) {
  auto extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (extension == ".bvh") {
    SmplMotion out;
    out.model_type = "soma";
    out.soma_sequence = std::make_shared<SomaRaw>(read_soma_bvh(path, {}));
    auto &m = out.soma_sequence->metadata;
    out.pose =
        at::empty({std::stoll(m.find("num_frames")->text), 0}, at::kFloat);
    out.translation = at::zeros({out.pose.size(0), 3}, at::kFloat);
    out.betas = at::zeros({10}, at::kFloat);
    out.fps = m.find("fps")->real;
    out.source_format = m.find("source_format")->text;
    out.source_file = path.string();
    return out;
  }
  bool flat = std::filesystem::is_directory(path);
  if (!flat && extension != ".npz")
    return select_collection_motion(path, "", 0).second;
  std::map<std::string, Array> a;
  if (flat) {
    for (auto key :
         {"poses", "smpl_pose_axis_angle", "transl", "trans", "betas", "gender",
          "model_type", "mocap_framerate", "output_up", "scale"})
      if (std::filesystem::exists(path / (std::string(key) + ".npy")))
        a[key] = read_npy(path / (std::string(key) + ".npy"));
  } else
    for (auto &[key, value] : load_cache_fields(
             path, {"poses", "pose_aa", "root_orient", "pose_body", "trans",
                    "trans_orig", "betas", "beta", "gender", "mocap_frame_rate",
                    "mocap_framerate", "fps", "samp_output_up", "output_up",
                    "human_scale", "human_scale_mode"}))
      a[key] = value;
  auto tensor = [&](const char *key) {
    return array_tensor(a.at(key)).to(at::kFloat);
  };
  auto string = [&](const char *key, const char *fallback) {
    return a.contains(key) ? array_metadata_string(a.at(key), flat)
                           : std::string(fallback);
  };
  auto scalar = [&](const char *key, double fallback) {
    if (!a.contains(key))
      return fallback;
    auto value = array_tensor(a.at(key));
    if (flat) {
      if (!value.numel())
        throw Error("IndexError",
                    "index 0 is out of bounds for axis 0 with size 0");
      return value.reshape({-1})[0].item<double>();
    }
    if (value.numel() != 1)
      throw Error("TypeError",
                  "only length-1 arrays can be converted to Python scalars");
    return value.item<double>();
  };
  SmplMotion out;
  if (flat) {
    auto pose = tensor(a.contains("poses") ? "poses" : "smpl_pose_axis_angle");
    out.pose = pose.reshape({pose.size(0), -1});
    out.translation = tensor(a.contains("transl") ? "transl" : "trans")
                          .reshape({out.pose.size(0), 3});
    out.betas = tensor("betas").reshape({-1});
    if (lower(string("model_type", "smplx")) != "smplx")
      throw std::invalid_argument("Expected SMPL-X sequence");
    out.fps = scalar("mocap_framerate", 30.);
    out.output_up = lower(string("output_up", "z"));
    out.human_scale = scalar("scale", 1.);
    out.source_format = "smplx_npy_sequence";
  } else {
    if (a.contains("poses")) {
      auto pose = tensor("poses");
      out.pose = pose.reshape({pose.size(0), -1});
    } else if (a.contains("pose_aa")) {
      auto pose = tensor("pose_aa");
      out.pose = pose.reshape({pose.size(0), -1});
    } else if (a.contains("root_orient") && a.contains("pose_body")) {
      auto root = tensor("root_orient").reshape({-1, 3});
      auto body = tensor("pose_body").reshape({root.size(0), -1});
      out.pose = at::cat({root, body}, 1);
    } else
      throw std::invalid_argument(
          "motion does not contain poses, pose_aa, or root_orient/pose_body");
    auto opts = at::TensorOptions().dtype(at::kFloat);
    out.translation = a.contains("trans") ? tensor("trans")
                      : a.contains("trans_orig")
                          ? tensor("trans_orig")
                          : at::zeros({out.pose.size(0), 3}, opts);
    if (out.translation.numel() != out.pose.size(0) * 3)
      throw Error("ValueError", "cannot reshape array of size " +
                                    std::to_string(out.translation.numel()) +
                                    " into shape (" +
                                    std::to_string(out.pose.size(0)) + ",3)");
    out.translation = out.translation.reshape({out.pose.size(0), 3});
    out.betas = (a.contains("betas")  ? tensor("betas")
                 : a.contains("beta") ? tensor("beta")
                                      : at::zeros({10}, opts))
                    .reshape({-1});
    out.fps = scalar("mocap_frame_rate",
                     scalar("mocap_framerate", scalar("fps", 30.)));
    out.output_up = lower(a.contains("samp_output_up")
                              ? array_metadata_string(a.at("samp_output_up"))
                              : string("output_up", "z"));
    out.human_scale = scalar("human_scale", 1.);
    out.scale_mode = string("human_scale_mode", "off");
    out.source_format = "smplx_npz";
  }
  out.gender = lower(string("gender", "neutral"));
  out.source_file = path.string();
  return out;
}
std::pair<std::string, SmplMotion>
select_smpl_motion(const std::filesystem::path &path, const std::string &key,
                   int64_t index) {
  namespace fs = std::filesystem;
  std::vector<std::pair<std::string, SmplMotion>> motions;
  auto add = [&](const std::string &name, const SmplMotion &motion) {
    for (auto &[existing, value] : motions)
      if (existing == name) {
        value = motion;
        return;
      }
    motions.emplace_back(name, motion);
  };
  if (fs::is_directory(path)) {
    bool flat =
        (fs::exists(path / "poses.npy") ||
         fs::exists(path / "smpl_pose_axis_angle.npy")) &&
        (fs::exists(path / "transl.npy") || fs::exists(path / "trans.npy")) &&
        fs::exists(path / "betas.npy");
    std::vector<fs::path> nr_models;
    for (auto &entry : fs::directory_iterator(path))
      if (entry.path().extension() == ".fbx")
        nr_models.push_back(entry.path());
    bool nr = !nr_models.empty() &&
              fs::is_directory(path / "motion_actor_retarget_205_with_ids");
    if (nr) {
      std::sort(nr_models.begin(), nr_models.end());
      std::vector<fs::path> files;
      for (auto &entry :
           fs::directory_iterator(path / "motion_actor_retarget_205_with_ids"))
        if (entry.path().extension() == ".bvh")
          files.push_back(entry.path());
      std::sort(files.begin(), files.end());
      if (files.empty())
        throw Error("FileNotFoundError", "No NR BVH motions found under " +
                                             fs::absolute(path).string());
      for (auto &file : files) {
        std::ifstream input(file);
        std::string line;
        int64_t count = 0;
        double dt = 0.;
        bool have_count = false, have_time = false;
        while (std::getline(input, line)) {
          auto pos = line.find_first_not_of(" \t\r\n");
          line = pos == std::string::npos ? "" : line.substr(pos);
          if (line.starts_with("Frames:")) {
            count = std::stoll(line.substr(7));
            have_count = true;
          } else if (line.starts_with("Frame Time:")) {
            dt = std::stod(line.substr(11));
            have_time = true;
            break;
          }
        }
        if (!have_count || !have_time)
          throw Error("ValueError",
                      "BVH motion header is incomplete: " + file.string());
        if (dt == 0.)
          throw Error("ZeroDivisionError", "float division by zero");
        SmplMotion motion;
        motion.nr_sequence = std::make_shared<NrSequence>();
        motion.nr_sequence->root = fs::canonical(path);
        motion.nr_sequence->fbx_path = fs::canonical(nr_models.front());
        motion.nr_sequence->bvh_path = fs::canonical(file);
        motion.pose = at::empty({count, 0}, at::kFloat);
        motion.translation = at::zeros({count, 3}, at::kFloat);
        motion.betas = at::zeros({10}, at::kFloat);
        motion.model_type = "nr_fbx";
        motion.source_format = "nr_fbx_bvh";
        motion.source_file = motion.nr_sequence->bvh_path.string();
        motion.output_up = "y";
        motion.fps = 1. / dt;
        add(file.stem().string(), motion);
        add(file.filename().string(), motion);
      }
    } else if (flat) {
      auto motion = load_smpl_motion(path);
      add(path.filename().string(), motion);
      add(path.stem().string(), motion);
    } else {
      std::vector<fs::path> files;
      for (auto &entry : fs::directory_iterator(path))
        if (entry.path().extension() == ".npz" ||
            entry.path().extension() == ".bvh")
          files.push_back(entry.path());
      std::sort(files.begin(), files.end());
      if (files.empty())
        throw Error("FileNotFoundError",
                    "No .npz or .bvh motion files found in " + path.string() +
                        ".");
      for (auto &file : files) {
        auto motion = load_smpl_motion(file);
        add(file.stem().string(), motion);
        add(file.filename().string(), motion);
      }
    }
  } else if (lower(path.extension().string()) != ".npz" &&
             lower(path.extension().string()) != ".bvh") {
    return select_collection_motion(path, key, index);
  } else
    add(path.stem().string(), load_smpl_motion(path));
  if (!key.empty()) {
    for (auto &entry : motions)
      if (entry.first == key)
        return entry;
    std::string first;
    for (size_t i = 0; i < std::min(size_t(8), motions.size()); ++i) {
      if (i)
        first += ", ";
      first += motions[i].first;
    }
    throw Error("KeyError",
                "Sequence key '" + key + "' not found. First keys: " + first);
  }
  if (index < 0 || size_t(index) >= motions.size())
    throw Error("IndexError", "seq_index=" + std::to_string(index) +
                                  " outside [0, " +
                                  std::to_string(motions.size()) + ")");
  return motions[index];
}
std::vector<int32_t> slice_frames(int64_t count, int64_t start, int64_t end,
                                  int64_t stride, int64_t maximum) {
  end = end < 0 ? count : std::min(end, count);
  stride = std::max<int64_t>(1, stride);
  std::vector<int32_t> out;
  for (int64_t i = start; i < end; ++i) {
    out.push_back(static_cast<int32_t>(i));
    if (maximum > 0 && out.size() >= static_cast<size_t>(maximum))
      break;
    if (i > std::numeric_limits<int64_t>::max() - stride)
      break;
    i += stride - 1;
  }
  if (out.empty())
    throw std::invalid_argument("No frames selected.");
  return out;
}
BodyOutput smpl_motion_batch(const SmplxModel &model, const SmplMotion &motion,
                             const std::vector<int32_t> &frames) {
  std::vector<int64_t> indices(frames.begin(), frames.end());
  for (auto &i : indices)
    if (i < 0)
      i += motion.pose.size(0);
  auto ids =
      at::from_blob(indices.data(), {static_cast<int64_t>(indices.size())},
                    at::TensorOptions().dtype(at::kLong))
          .clone();
  auto pose = motion.pose.index_select(0, ids);
  std::vector<int64_t> translation_indices(frames.begin(), frames.end());
  for (auto &i : translation_indices) {
    if (i < 0) i += motion.translation.size(0);
    if (i < 0 || i >= motion.translation.size(0))
      throw Error("IndexError", "motion translation frame index out of bounds");
  }
  auto translation_ids = at::from_blob(translation_indices.data(),
      {static_cast<int64_t>(translation_indices.size())}, at::kLong).clone();
  auto translation = motion.translation.index_select(0, translation_ids);
  auto betas = motion.betas.slice(0, 0, 10);
  if (betas.numel() < 10)
    betas = at::constant_pad_nd(betas, {0, 10 - betas.numel()}, 0);
  betas = betas.unsqueeze(0).repeat({static_cast<int64_t>(frames.size()), 1});
  auto output = model.forward(betas, pose, translation);
  output.vertices = output.vertices.detach().to(at::kCPU).contiguous();
  output.joints = output.joints.detach().to(at::kCPU).contiguous();
  output.shaped = at::Tensor();
  std::string mode = lower(motion.scale_mode);
  bool close = std::abs(motion.human_scale - 1.) <= 1e-8 + 1e-5;
  float scale = static_cast<float>(motion.human_scale);
  if ((mode == "local" || mode == "world") && !close) {
    auto trans = translation.contiguous();
    auto *origin = trans.data_ptr<float>();
    for (auto *t : {&output.vertices, &output.joints}) {
      float *data = t->data_ptr<float>();
      size_t points = t->size(1);
      for (size_t f = 0; f < frames.size(); ++f)
        for (size_t j = 0; j < points; ++j)
          for (int k = 0; k < 3; ++k) {
            auto &value = data[(f * points + j) * 3 + k];
            value = mode == "local" ? (value - origin[f * 3 + k]) * scale +
                                          origin[f * 3 + k]
                                    : value * scale;
          }
    }
  }
  return output;
}
} // namespace umr
