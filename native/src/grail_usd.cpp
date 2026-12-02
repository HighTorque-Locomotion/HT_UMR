#include "umr/grail_usd.hpp"
#include "umr/mesh_winding.hpp"
#include "umr/numerics.hpp"
#include "umr/value.hpp"
#include <fstream>
#include <iomanip>
#include <pxr/base/vt/array.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <sstream>
PXR_NAMESPACE_USING_DIRECTIVE
namespace umr {
namespace fs = std::filesystem;
void export_grail_usd_obj(const fs::path &usd, const fs::path &obj,
                          const fs::path &texture,
                          const std::array<double, 3> &scale) {
  auto stage = UsdStage::Open(usd.string());
  if (!stage)
    throw Error("ValueError", "Could not open GRAIL USD: " + usd.string());
  UsdGeomXformCache cache;
  std::vector<std::string> vertex_lines, uv_lines, face_lines;
  size_t vertex_offset = 0, uv_offset = 0;
  for (auto prim : stage->Traverse()) {
    if (!prim.IsA<UsdGeomMesh>())
      continue;
    UsdGeomMesh mesh(prim);
    VtVec3fArray points;
    if (!mesh.GetPointsAttr().Get(&points))
      throw Error("ValueError", "USD mesh points are missing");
    auto matrix = cache.GetLocalToWorldTransform(prim);
    std::vector<double> homogeneous(points.size() * 4), transform(16);
    for (size_t i = 0; i < points.size(); ++i) {
      for (size_t j = 0; j < 3; ++j)
        homogeneous[i * 4 + j] = points[i][j];
      homogeneous[i * 4 + 3] = 1.;
    }
    for (size_t i = 0; i < 4; ++i)
      for (size_t j = 0; j < 4; ++j)
        transform[i * 4 + j] = matrix[i][j];
    auto world = matmul({homogeneous.data(), points.size(), 4, 4, 1},
                        {transform.data(), 4, 4, 1, 4});
    VtIntArray counts, indices;
    mesh.GetFaceVertexCountsAttr().Get(&counts);
    mesh.GetFaceVertexIndicesAttr().Get(&indices);
    auto st = UsdGeomPrimvarsAPI(prim).GetPrimvar(TfToken("st"));
    if (!st)
      throw Error("RuntimeError", "Accessed invalid attribute as a primvar");
    VtValue uv_value;
    VtIntArray uv_indices;
    std::vector<std::array<double, 2>> uvs;
    std::string interpolation;
    if (st) {
      st.Get(&uv_value);
      st.GetIndices(&uv_indices);
      interpolation = st.GetInterpolation().GetString();
      if (uv_value.IsHolding<VtVec2fArray>()) {
        for (auto &uv : uv_value.UncheckedGet<VtVec2fArray>())
          uvs.push_back({double(uv[0]), double(uv[1])});
      } else if (uv_value.IsHolding<VtVec2dArray>()) {
        for (auto &uv : uv_value.UncheckedGet<VtVec2dArray>())
          uvs.push_back({uv[0], uv[1]});
      } else if (!uv_value.IsEmpty())
        throw Error("ValueError", "Unsupported USD texture coordinate type");
    }
    for (size_t i = 0; i < points.size(); ++i) {
      std::ostringstream line;
      line << std::setprecision(9) << "v " << world[i * 4] * scale[0] << " "
           << world[i * 4 + 1] * scale[1] << " " << world[i * 4 + 2] * scale[2];
      vertex_lines.push_back(line.str());
    }
    for (auto &uv : uvs) {
      std::ostringstream line;
      line << std::setprecision(9) << "vt " << uv[0] << " " << uv[1];
      uv_lines.push_back(line.str());
    }
    size_t cursor = 0;
    for (auto count : counts) {
      for (int corner = 1; corner + 1 < count; ++corner) {
        std::string line = "f";
        for (int local : {0, corner, corner + 1}) {
          size_t position = cursor + local;
          if (position >= indices.size())
            throw Error("IndexError", "USD polygon index out of bounds");
          int64_t vi = indices[position];
          line += " " + std::to_string(vi + vertex_offset + 1);
          if (!uvs.empty()) {
            int64_t ti = 0;
            if (interpolation == "faceVarying") {
              if (!uv_indices.empty()) {
                if (position >= uv_indices.size())
                  throw Error("IndexError", "USD UV index out of bounds");
                ti = uv_indices[position];
              } else
                ti = position;
            } else if (interpolation == "vertex" || interpolation == "varying")
              ti = vi;
            line += "/" + std::to_string(ti + uv_offset + 1);
          }
        }
        face_lines.push_back(line);
      }
      cursor += count;
    }
    vertex_offset += points.size();
    uv_offset += uvs.size();
  }
  if (vertex_lines.empty() || face_lines.empty())
    throw Error("ValueError",
                "No triangle mesh found in GRAIL USD: " + usd.string());
  auto mtl = obj;
  mtl.replace_extension(".mtl");
  {
    std::ofstream out(obj);
    out << "mtllib " << mtl.filename().string() << "\nusemtl grail_object\n";
    for (auto *lines : {&vertex_lines, &uv_lines, &face_lines})
      for (auto &line : *lines)
        out << line << "\n";
    if (!out)
      throw Error("OSError", "Cannot write GRAIL OBJ");
  }
  {
    std::ofstream out(mtl);
    out << "newmtl grail_object\nKd 1 1 1\nKa 0 0 0\nKs 0.05 0.05 0.05\n";
    if (!texture.empty())
      out << "map_Kd " << fs::weakly_canonical(texture).generic_string()
          << "\n";
    if (!out)
      throw Error("OSError", "Cannot write GRAIL material");
  }
  repair_obj_winding(obj);
}
} // namespace umr
