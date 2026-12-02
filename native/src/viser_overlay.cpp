#include "umr/viser_overlay.hpp"
#include "umr/numerics.hpp"
#include "umr/smplx.hpp"
#include "umr/sort.hpp"
#include "umr/value.hpp"
#include <ATen/TensorIndexing.h>
#include <cstring>
#include <map>
namespace umr {
namespace {
Array result_array(const at::Tensor &input) {
  if (input.scalar_type() != at::kByte)
    return tensor_array(input);
  auto t = input.contiguous();
  std::vector<std::byte> bytes(t.nbytes());
  if (!bytes.empty())
    std::memcpy(bytes.data(), t.const_data_ptr(), bytes.size());
  return make_array("|u1",
                    std::vector<size_t>(t.sizes().begin(), t.sizes().end()),
                    false, std::move(bytes));
}
at::Tensor world(const mjModel *m, const mjData *d, const at::Tensor &geom,
                 const at::Tensor &positions, const at::Tensor &ids) {
  auto g = geom.to(at::kInt).contiguous(),
       p = positions.to(at::kDouble).contiguous(),
       selected = ids.to(at::kInt).contiguous();
  if (p.dim() != 2 || p.size(1) != 3)
    throw Error("ValueError", "Viser local points require (N,3)");
  auto out = at::empty({selected.numel(), 3}, at::kFloat);
  std::map<int, std::vector<std::pair<int64_t, int64_t>>> groups;
  for (int64_t i = 0; i < selected.numel(); ++i) {
    int64_t index = selected.data_ptr<int>()[i],
            gi = index < 0 ? index + g.numel() : index,
            pi = index < 0 ? index + p.size(0) : index;
    if (gi < 0 || gi >= g.numel() || pi < 0 || pi >= p.size(0))
      throw Error("IndexError", "Viser slot index out of bounds");
    int id = g.data_ptr<int>()[gi];
    if (id < 0)
      id += m->ngeom;
    if (id < 0 || id >= m->ngeom)
      throw Error("IndexError", "Viser geom index out of bounds");
    groups[id].emplace_back(i, pi);
  }
  for (auto &[id, rows] : groups) {
    std::vector<double> local;
    for (auto [row, index] : rows)
      local.insert(local.end(), p.data_ptr<double>() + index * 3,
                   p.data_ptr<double>() + index * 3 + 3);
    auto rotated = matmul({local.data(), rows.size(), 3, 3, 1},
                          {d->geom_xmat + id * 9, 3, 3, 1, 3});
    for (size_t i = 0; i < rows.size(); ++i)
      for (int j = 0; j < 3; ++j)
        out.data_ptr<float>()[rows[i].first * 3 + j] =
            rotated[i * 3 + j] + d->geom_xpos[id * 3 + j];
  }
  return out;
}
} // namespace
Array viser_rgb_u8(const Array &input) {
  auto colors = array_tensor(input);
  if (colors.dim() == 1)
    colors = colors.reshape({1, -1});
  colors = colors.index({at::indexing::Slice(), at::indexing::Slice(0, 3)});
  bool floating = colors.is_floating_point(), scale = false;
  if (floating && colors.numel()) {
    auto flat = colors.to(at::kDouble).contiguous();
    double maximum = -INFINITY;
    for (int64_t i = 0; i < flat.numel(); ++i)
      if (!std::isnan(flat.data_ptr<double>()[i]))
        maximum = std::max(maximum, flat.data_ptr<double>()[i]);
    scale = maximum <= 1. + 1e-6;
  }
  if (scale)
    colors = colors * 255.;
  colors = at::clamp(at::round(colors), 0, 255).to(at::kByte);
  return result_array(colors);
}
Cache prepare_viser_overlay_frame(const mjModel *m, const mjData *d,
                                  const Cache &fields, int64_t frame) {
  std::map<std::string, at::Tensor> f;
  for (auto &[k, a] : fields)
    f.emplace(k, array_tensor(a));
  Cache result;
  auto put = [&](const std::string &k, at::Tensor a) {
    result.emplace_back(k, result_array(a));
  };
  if (f.contains("source.points")) {
    auto ids = f.at("source.slot_ids").to(at::kLong);
    auto points = f.at("source.points")[frame].index({ids}).to(at::kFloat) +
                  f.at("source.offset").to(at::kFloat);
    put("source.points", points);
    result.emplace_back("source.colors",
                        viser_rgb_u8(tensor_array(f.at("source.colors"))));
  }
  if (f.contains("robot.geom_ids")) {
    put("robot.points", world(m, d, f.at("robot.geom_ids"),
                              f.at("robot.local_pos"), f.at("robot.slot_ids")));
    result.emplace_back("robot.colors",
                        viser_rgb_u8(tensor_array(f.at("robot.colors"))));
  }
  if (f.contains("ground.distances")) {
    auto distances =
        f.at("ground.distances")[frame].to(at::kFloat).contiguous();
    auto rank =
        f.at("ground.rank_distances")[frame].to(at::kFloat).contiguous();
    double threshold = f.at("ground.threshold").item<double>();
    std::vector<int> active;
    for (int64_t i = 0; i < distances.numel(); ++i)
      if (distances.data_ptr<float>()[i] <= float(threshold))
        active.push_back(i);
    int64_t maximum = f.at("ground.max_points").item<int64_t>();
    if (maximum > 0 && active.size() > size_t(maximum)) {
      std::vector<double> values;
      for (auto i : active)
        values.push_back(rank.data_ptr<float>()[i]);
      auto order = argsort(values);
      std::vector<int> chosen;
      for (int64_t i = 0; i < maximum; ++i)
        chosen.push_back(active[order[i]]);
      active = std::move(chosen);
    }
    auto ids = at::empty({int64_t(active.size())}, at::kInt);
    if (!active.empty())
      std::memcpy(ids.data_ptr<int>(), active.data(),
                  active.size() * sizeof(int));
    put("ground.points",
        world(m, d, f.at("ground.geom_ids"), f.at("ground.local_pos"), ids));
    auto selected = distances.index({ids.to(at::kLong)});
    threshold = std::max(threshold, 1e-8);
    auto t = at::clamp(selected / threshold, 0, 1).unsqueeze(1);
    auto near = at::tensor({255.f, 10.f, 5.f}, at::kFloat),
         far = at::tensor({255.f, 235.f, 13.f}, at::kFloat);
    auto colors = at::clamp(at::round(near.unsqueeze(0) * (1. - t) +
                                      far.unsqueeze(0) * t),
                            0, 255)
                      .to(at::kByte);
    put("ground.colors", colors);
  }
  return result;
}
} // namespace umr
