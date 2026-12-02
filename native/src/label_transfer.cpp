#include "umr/label_transfer.hpp"
#include "umr/smplx.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <minizip/unzip.h>
namespace umr {
namespace {
Pickle state(const Pickle &p) {
  if (p->kind == PickleValue::Kind::Dict)
    return p;
  for (auto i = p->items.rbegin(); i != p->items.rend(); ++i)
    if ((*i)->kind == PickleValue::Kind::Dict)
      return *i;
  throw Error("ValueError", "Sparse transfer pickle has no state");
}
at::Tensor tensor(const Pickle &s, const char *key, at::ScalarType type) {
  auto p = s->find(key);
  if (!p || !p->array)
    throw Error("ValueError",
                std::string("Sparse transfer missing array: ") + key);
  return array_tensor(*p->array).to(type).contiguous();
}
std::filesystem::path expanded(std::string path) {
  if (path.starts_with("~/")) {
    auto home = std::getenv("HOME");
    if (home)
      path = std::string(home) + path.substr(1);
  }
  return path;
}
} // namespace
std::vector<int> transfer_vertex_labels(const Pickle &matrix,
                                        const std::vector<int> &labels,
                                        size_t source_count) {
  auto s = state(matrix), shape = s->find("_shape");
  if (!shape || shape->items.size() != 2 ||
      shape->items[0]->kind!=PickleValue::Kind::Integer ||
      shape->items[1]->kind!=PickleValue::Kind::Integer ||
      shape->items[0]->integer<0 || shape->items[1]->integer<0)
    throw Error("ValueError",
                "Expected two-dimensional sparse transfer matrix");
  size_t rows = shape->items[0]->integer, cols = shape->items[1]->integer;
  auto data = tensor(s, "data", at::kDouble);
  std::vector<std::vector<std::pair<int64_t, double>>> entries(rows);
  if (matrix->text.find("csr_") != std::string::npos ||
      matrix->text.find("csc_") != std::string::npos) {
    bool csr = matrix->text.find("csr_") != std::string::npos;
    auto indices = tensor(s, "indices", at::kLong),
         indptr = tensor(s, "indptr", at::kLong);
    size_t major = csr ? rows : cols;
    if (size_t(indptr.numel()) != major + 1 || indices.numel() != data.numel())
      throw Error("ValueError", "Invalid compressed sparse transfer shape");
    for (size_t i = 0; i < major; ++i) {
      auto begin = indptr.data_ptr<int64_t>()[i],
           end = indptr.data_ptr<int64_t>()[i + 1];
      if (begin < 0 || end < begin || end > data.numel())
        throw Error("ValueError", "Invalid sparse pointer");
      for (int64_t j = begin; j < end; ++j) {
        auto index = indices.data_ptr<int64_t>()[j];
        size_t row = csr ? i : size_t(index);
        int64_t col = csr ? index : int64_t(i);
        entries.at(row).emplace_back(col, data.data_ptr<double>()[j]);
      }
    }
  } else if (matrix->text.find("coo_") != std::string::npos) {
    auto coordinates = s->find("coords");
    auto row = coordinates ? coordinates->items.at(0) : s->find("row"),
         col = coordinates ? coordinates->items.at(1) : s->find("col");
    if (!row || !col || !row->array || !col->array)
      throw Error("ValueError", "Missing COO coordinates");
    auto r = array_tensor(*row->array).to(at::kLong).contiguous(),
         c = array_tensor(*col->array).to(at::kLong).contiguous();
    if (r.numel() != data.numel() || c.numel() != data.numel())
      throw Error("ValueError", "COO coordinate size mismatch");
    for (int64_t i = 0; i < data.numel(); ++i)
      entries.at(r.data_ptr<int64_t>()[i])
          .emplace_back(c.data_ptr<int64_t>()[i], data.data_ptr<double>()[i]);
    auto canonical = s->find("has_canonical_format");
    bool already_canonical =
        canonical && (canonical->boolean || canonical->kind==PickleValue::Kind::BigInteger || canonical->integer != 0);
    for (auto &entry : entries) {
      if (already_canonical)
        continue;
      // scipy csr_sort_indices uses std::sort, and skips it when indices are
      // already sorted. A stable sort changes cancellation-sensitive sums.
      auto less = [](auto &a, auto &b) { return a.first < b.first; };
      if (!std::is_sorted(entry.begin(), entry.end(), less))
        std::sort(entry.begin(), entry.end(), less);
      std::vector<std::pair<int64_t, double>> merged;
      for (auto value : entry) {
        if (!merged.empty() && merged.back().first == value.first) {
          auto sum = merged.back().second + value.second;
          if (s->find("data")->array->dtype == "<f4")
            sum = float(sum);
          merged.back().second = sum;
        } else
          merged.push_back(value);
      }
      entry = std::move(merged);
    }
  } else
    throw Error("ValueError",
                "Unsupported sparse transfer layout: " + matrix->text);
  std::vector<int> result(rows);
  for (size_t row = 0; row < rows; ++row) {
    std::vector<std::pair<int, double>> valid;
    for (auto [col, weight] : entries[row]) {
      if (col >= int64_t(source_count))
        continue;
      if (col < 0)
        col += labels.size();
      if (col < 0 || size_t(col) >= labels.size())
        throw Error("IndexError", "Source label index out of bounds");
      int label = labels[col];
      if (label)
        valid.emplace_back(label, weight);
    }
    if (valid.empty())
      continue;
    int maximum = 0;
    for (auto [label, w] : valid) {
      if (label < 0)
        throw Error("ValueError",
                    "'list' argument must have no negative elements");
      maximum = std::max(maximum, label);
    }
    std::vector<double> scores(maximum + 1);
    for (auto [label, w] : valid)
      scores[label] += std::isnan(w) ? w : std::max(w, 0.);
    size_t best = 0;
    for (size_t i = 1; i < scores.size(); ++i)
      if (!std::isnan(scores[best]) &&
          (std::isnan(scores[i]) || scores[i] > scores[best]))
        best = i;
    if (scores[best] > 0.)
      result[row] = best;
    else {
      size_t index = 0;
      for (size_t i = 1; i < valid.size(); ++i)
        if (!std::isnan(valid[index].second) &&
            (std::isnan(valid[i].second) ||
             std::abs(valid[i].second) > std::abs(valid[index].second)))
          index = i;
      result[row] = valid[index].first;
    }
  }
  return result;
}
std::vector<int> load_smpl_transfer_labels(const std::filesystem::path &root,
                                           const std::vector<int> &labels) {
  std::vector<std::filesystem::path> paths;
  if (auto env = std::getenv("MODEL_TRANSFER_ZIP"); env && *env)
    paths.push_back(expanded(env));
  paths.insert(paths.end(),
               {root / "model_transfer.zip", root / "assets/model_transfer.zip",
                root.parent_path() / "model_transfer.zip"});
  std::filesystem::path path;
  for (auto &p : paths)
    if (std::filesystem::exists(p)) {
      path = p;
      break;
    }
  if (path.empty()) {
    std::string candidates;
    for (auto &p : paths) {
      if (!candidates.empty())
        candidates += ", ";
      candidates += p.string();
    }
    throw Error("FileNotFoundError",
                "Could not find model_transfer.zip for SMPLX-to-SMPL segment "
                "transfer. Set MODEL_TRANSFER_ZIP or place it at one of: " +
                    candidates);
  }
  auto zip = unzOpen64(path.c_str());
  if (!zip)
    throw Error("BadZipFile", "File is not a zip file");
  struct Close {
    unzFile file;
    ~Close() { unzClose(file); }
  } close{zip};
  const char *member = "smplx2smpl_deftrafo_setup.pkl";
  if (unzLocateFile(zip, member, 1) != UNZ_OK)
    throw Error("KeyError", std::string("There is no item named '") + member +
                                "' in the archive");
  unz_file_info64 info{};
  if (unzGetCurrentFileInfo64(zip, &info, nullptr, 0, nullptr, 0, nullptr, 0) !=
          UNZ_OK ||
      unzOpenCurrentFile(zip) != UNZ_OK)
    throw Error("BadZipFile", "Cannot read transfer ZIP member");
  std::vector<std::byte> bytes(info.uncompressed_size);
  size_t offset = 0;
  while (offset < bytes.size()) {
    int n =
        unzReadCurrentFile(zip, bytes.data() + offset,
                           std::min(size_t(1 << 20), bytes.size() - offset));
    if (n <= 0)
      throw Error("BadZipFile", "Truncated transfer ZIP member");
    offset += n;
  }
  if (unzCloseCurrentFile(zip) != UNZ_OK)
    throw Error("BadZipFile", "Bad transfer ZIP CRC");
  auto data = decode_pickle(bytes), matrix = data->find("mtx");
  if (data->kind != PickleValue::Kind::Dict || !matrix)
    throw Error("ValueError",
                std::string(member) + " in " + path.string() +
                    " does not contain a transfer matrix under key 'mtx'.");
  auto shape = state(matrix)->find("_shape");
  if (!shape || shape->items.empty() || shape->items[0]->integer != 6890)
    throw Error("ValueError", "Expected SMPL transfer target rows=6890, got " +
                                  std::to_string(shape && shape->items.size()
                                                     ? shape->items[0]->integer
                                                     : 0) +
                                  ".");
  return transfer_vertex_labels(matrix, labels, labels.size());
}
} // namespace umr
