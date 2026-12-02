#include "umr/training.hpp"
#include "umr/arguments.hpp"
#include "umr/smplx.hpp"
#include "umr/training_checkpoint.hpp"
#include <ATen/Parallel.h>
#include <map>
#include <torch/utils.h>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  at::set_num_threads(1);
  std::map<std::string, at::Tensor> input;
  for (auto &[k, a] : umr::load_cache(argv[1]))
    input[k] = umr::array_tensor(a);
  torch::manual_seed(71);
  auto model =
      umr::CorrespondenceModel(input.at("template"), std::stoll(argv[4]),
                               std::stoll(argv[5]), bool(std::stoi(argv[6])));
  auto device = at::Device(argv[3]);
  model->to(device);
  umr::Cache result;
  auto add = [&](std::string key, at::Tensor value) {
    result.emplace_back(key, umr::tensor_array(value.detach().cpu()));
  };
  for (auto &p : model->named_parameters())
    add("initial." + p.key(), p.value());
  auto [recon, residual, latent] =
      model->forward(input.at("source").to(device));
  auto loss =
      umr::correspondence_loss(recon, residual, input.at("target").to(device),
                               input.at("edges").to(device));
  loss.total.backward();
  add("recon", recon);
  add("residual", residual);
  add("latent", latent);
  add("chamfer", loss.chamfer);
  add("repulsion", loss.repulsion);
  add("regular", loss.regular);
  add("smooth", loss.edge);
  add("loss", loss.total);
  for (auto &p : model->named_parameters())
    add("grad." + p.key(), p.value().grad());
  for (auto &p : model->named_buffers())
    add("buffer." + p.key(), p.value());
  umr::CorrespondenceAdamW optimizer(model->parameters());
  for (int iteration = 0; iteration < 3; ++iteration) {
    if (iteration) {
      model->zero_grad(true);
      auto [r, s, l] = model->forward(input.at("source").to(device));
      auto value = umr::correspondence_loss(r, s, input.at("target").to(device),
                                            input.at("edges").to(device));
      value.total.backward();
    }
    optimizer.step(.001 * (iteration + 1));
    size_t i = 0;
    for (auto &p : model->named_parameters()) {
      auto prefix = "step" + std::to_string(iteration) + "." + p.key();
      add(prefix, p.value());
      auto &state = optimizer.state().at(i++);
      add(prefix + ".average", state.average);
      add(prefix + ".square", state.squared_average);
      add(prefix + ".counter", state.step);
    }
  }
  auto args = umr::parse_training_arguments(
      {"--epochs", "4", "--lr-scheduler", "none", "--device", argv[3]});
  umr::save_training_checkpoint(
      std::string(argv[2]) + ".pt", model, optimizer, args,
      {"smplx_neutral", "unitree_g1"},
      at::arange(input.at("template").size(0), at::kInt), input.at("edges"), 1,
      .003);
  umr::save_cache(argv[2], result);
}
