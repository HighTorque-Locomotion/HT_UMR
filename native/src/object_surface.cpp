#include "umr/object_surface.hpp"
#include "umr/numerics.hpp"
#include "umr/object_xml.hpp"
#include "umr/soma_wrap.hpp"
#include "umr/training_surface.hpp"
#include <iomanip>
#include <libxml/parser.h>
#include <libxml/tree.h>
#include <mujoco/mujoco.h>
#include <sstream>
#include <unistd.h>
extern "C" {
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
at::Tensor object_surface_points(at::Tensor vertices, at::Tensor faces,
                                 int count, uint64_t seed) {
  vertices = vertices.to(at::kDouble).reshape({-1, 3});
  faces = faces.to(at::kLong).reshape({-1, 3});
  if (!vertices.size(0))
    return at::zeros({0, 3}, at::kFloat);
  if (count <= 0 || !faces.size(0))
    return vertices.to(at::kFloat);
  SurfaceSamplingOptions o;
  o.points = count;
  o.seed = seed;
  o.exterior = true;
  o.exterior_method = "first_hit";
  try {
    return sample_training_surface(vertices, faces, o).first;
  } catch (const Error &e) {
    if (std::string(e.what()).find("No valid mesh triangles") !=
        std::string::npos)
      throw Error(
          "ValueError",
          "Object mesh has no valid triangles for first_hit surface sampling.");
    throw;
  }
}
at::Tensor object_points_from_obj(const std::filesystem::path &path,
                                  const std::string &up, bool convert,
                                  int count, uint64_t seed, double object_scale,
                                  double mesh_scale) {
  auto mesh = read_segment_obj(path);
  auto vertices = at::from_blob(mesh.vertices.data(),
                                {int64_t(mesh.vertices.size()), 3}, at::kFloat)
                      .clone();
  auto faces = at::from_blob(mesh.faces.data(), {int64_t(mesh.faces.size()), 3},
                             at::kInt)
                   .clone();
  auto name = up;
  for (char &c : name)
    c = std::tolower(static_cast<unsigned char>(c));
  bool y = convert && name == "y";
  float basis[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  if (y) {
    basis[4] = 0;
    basis[5] = -1;
    basis[7] = 1;
    basis[8] = 0;
  }
  auto transformed = at::empty_like(vertices);
  auto n = vertices.size(0);
  if (n == 1)
    cblas_sgemv64_(101, 111, 3, 3, 1, basis, 3, vertices.data_ptr<float>(), 1,
                   0, transformed.data_ptr<float>(), 1);
  else if (n)
    cblas_sgemm64_(101, 111, 112, n, 3, 3, 1, vertices.data_ptr<float>(), 3,
                   basis, 3, 0, transformed.data_ptr<float>(), 3);
  for (int64_t i = 0; i < vertices.numel(); ++i) {
    auto &v = transformed.data_ptr<float>()[i];
    v *= float(object_scale);
    v *= float(mesh_scale);
  }
  return object_surface_points(transformed, faces, count, seed);
}
namespace {
bool named(xmlNode *n, const char *s) {
  return n->type == XML_ELEMENT_NODE && xmlStrEqual(n->name, BAD_CAST s);
}
std::string attr(xmlNode *n, const char *k, std::string fallback = {}) {
  auto p = xmlGetProp(n, BAD_CAST k);
  if (!p)
    return fallback;
  std::string s(reinterpret_cast<char *>(p));
  xmlFree(p);
  return s;
}
} // namespace
void prepare_object_xml(xmlNode *root, const std::filesystem::path &path,
                        double mesh_scale) {
  auto base = std::filesystem::absolute(path).parent_path();
  for (auto n = root->children; n; n = n->next)
    if (named(n, "compiler")) {
      auto meshdir = attr(n, "meshdir");
      if (!meshdir.empty()) {
        auto p = std::filesystem::path(meshdir);
        base =
            std::filesystem::weakly_canonical(p.is_absolute() ? p : base / p);
        xmlSetProp(n, BAD_CAST "meshdir", BAD_CAST base.c_str());
      }
    }
  for (auto a = root->children; a; a = a->next)
    if (named(a, "asset"))
      for (auto n = a->children; n; n = n->next)
        if (named(n, "mesh")) {
          auto file = attr(n, "file");
          if (!file.empty() && !std::filesystem::path(file).is_absolute()) {
            auto p = std::filesystem::weakly_canonical(base / file);
            xmlSetProp(n, BAD_CAST "file", BAD_CAST p.c_str());
          }
          if (std::abs(mesh_scale - 1.) >= 1e-12) {
            std::istringstream in(attr(n, "scale", "1 1 1"));
            std::vector<double> scales;
            double v;
            while (in >> v)
              scales.push_back(v);
            if (scales.size() != 3)
              scales = {1, 1, 1};
            std::ostringstream out;
            out << std::setprecision(12) << scales[0] * mesh_scale << ' '
                << scales[1] * mesh_scale << ' ' << scales[2] * mesh_scale;
            xmlSetProp(n, BAD_CAST "scale", BAD_CAST out.str().c_str());
          }
        }
}
at::Tensor object_points_from_mjcf(const std::filesystem::path &path, int count,
                                   uint64_t seed, double mesh_scale) {
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(
      xmlReadFile(path.c_str(), nullptr, XML_PARSE_NONET), xmlFreeDoc);
  if (!doc)
    throw Error("ParseError", path.string());
  auto root = xmlDocGetRootElement(doc.get());
  prepare_object_xml(root, path, mesh_scale);
  char tmp[] = "/tmp/umr_object_XXXXXX.xml";
  int fd = mkstemps(tmp, 4);
  if (fd < 0)
    throw Error("OSError", "Cannot create object MJCF");
  close(fd);
  struct Cleanup {
    const char *p;
    ~Cleanup() { unlink(p); }
  } cleanup{tmp};
  if (xmlSaveFormatFileEnc(tmp, doc.get(), "UTF-8", 0) < 0)
    throw Error("OSError", "Cannot write object MJCF");
  char error[2048] = {};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
      mj_loadXML(tmp, nullptr, error, sizeof(error)), mj_deleteModel);
  if (!m)
    throw Error("ValueError", error);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()),
                                                      mj_deleteData);
  mj_resetData(m.get(), d.get());
  mj_forward(m.get(), d.get());
  std::vector<int> all, visual;
  for (int g = 0; g < m->ngeom; ++g)
    if (m->geom_type[g] == mjGEOM_MESH) {
      all.push_back(g);
      if (m->geom_group[g] == 2 ||
          (!m->geom_contype[g] && !m->geom_conaffinity[g]))
        visual.push_back(g);
    }
  std::vector<double> vertices;
  std::vector<int32_t> faces;
  for (auto g : visual.empty() ? all : visual) {
    auto id = m->geom_dataid[g];
    if (id < 0)
      continue;
    auto va = m->mesh_vertadr[id], vn = m->mesh_vertnum[id],
         fa = m->mesh_faceadr[id], fn = m->mesh_facenum[id];
    std::vector<double> v(vn * 3);
    for (int i = 0; i < vn * 3; ++i)
      v[i] = m->mesh_vert[va * 3 + i];
    auto world = matmul({v.data(), size_t(vn), 3, 3, 1},
                        {d->geom_xmat + g * 9, 3, 3, 1, 3});
    auto offset = vertices.size() / 3;
    for (size_t i = 0; i < world.size(); ++i)
      world[i] += d->geom_xpos[g * 3 + i % 3];
    vertices.insert(vertices.end(), world.begin(), world.end());
    for (int i = 0; i < fn * 3; ++i)
      faces.push_back(m->mesh_face[fa * 3 + i] + offset);
  }
  if (vertices.empty())
    throw Error("ValueError", "Object XML has no mesh geoms for contact map: " +
                                  path.string());
  return object_surface_points(
      at::from_blob(vertices.data(), {int64_t(vertices.size() / 3), 3},
                    at::kDouble),
      at::from_blob(faces.data(), {int64_t(faces.size() / 3), 3}, at::kInt),
      count, seed);
}
} // namespace umr
