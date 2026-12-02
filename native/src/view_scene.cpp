#include "umr/view_scene.hpp"
#include "umr/value.hpp"
#include <fstream>
#include <functional>
#include <iomanip>
#include <libxml/parser.h>
#include <libxml/tree.h>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <vector>
namespace umr {
namespace {
namespace fs = std::filesystem;
const std::regex legacy("/media/[^/]+/Elements(?:/[^\\s\"'<>]+)?");
std::vector<std::string> parts(const fs::path &p) {
  std::vector<std::string> out;
  for (auto &v : p)
    if (v != ".")
      out.push_back(v.string());
  return out;
}
std::pair<bool, fs::path> strip(const std::string &s) {
  auto p = parts(s);
  std::vector<std::vector<std::string>> prefixes{
      {"unidynsolver", "unified_mmotion_retargeting"},
      {"unidynsolver", "UMR"},
      {"unified_mmotion_retargeting"},
      {"UMR"},
      {"unidynsolver"}};
  for (auto &prefix : prefixes)
    if (p.size() >= prefix.size() &&
        std::equal(prefix.begin(), prefix.end(), p.begin())) {
      fs::path result;
      for (size_t i = prefix.size(); i < p.size(); ++i)
        result /= p[i];
      return {true, result.empty() ? fs::path(".") : result};
    }
  return {false, {}};
}
std::string suffix(const std::string &s) {
  auto v = s.substr(s.find("/Elements") + 9);
  auto i = v.find_first_not_of('/');
  return i == std::string::npos ? "" : v.substr(i);
}
fs::path remap(const fs::path &p) {
  auto s = p.string();
  if (!std::regex_match(s, legacy))
    return p;
  auto tail = suffix(s);
  auto [found, path] = strip(tail);
  return found ? path : fs::path("..") / tail;
}
std::string relative_from_root(const fs::path &p, const fs::path &root) {
  return fs::absolute(p)
      .lexically_normal()
      .lexically_relative(fs::absolute(root).lexically_normal())
      .generic_string();
}
fs::path absolute_target(const std::string &s, const fs::path &root) {
  auto resolved = fs::weakly_canonical(s), base = fs::weakly_canonical(root);
  auto rp = resolved.lexically_relative(base);
  if (!rp.empty() && *rp.begin() != "..")
    return root / rp;
  auto tail = suffix(s);
  auto p = parts(tail);
  for (size_t i = 0; i < p.size(); ++i)
    if (p[i] == root.filename()) {
      fs::path out = root;
      for (size_t j = i + 1; j < p.size(); ++j)
        out /= p[j];
      return out;
    }
  auto [found, path] = strip(tail);
  return root / (found ? path : fs::path(tail));
}
std::string tag(xmlNode *n) { return reinterpret_cast<const char *>(n->name); }
std::string prop(xmlNode *n, const char *k) {
  auto p = xmlGetProp(n, BAD_CAST k);
  if (!p)
    return {};
  std::string out(reinterpret_cast<char *>(p));
  xmlFree(p);
  return out;
}
void attr(xmlNode *n, const char *k, const std::string &v) {
  xmlSetProp(n, BAD_CAST k, BAD_CAST v.c_str());
}
std::vector<xmlNode *> children(xmlNode *n, const std::string &name) {
  std::vector<xmlNode *> out;
  for (auto *c = n->children; c; c = c->next)
    if (c->type == XML_ELEMENT_NODE && tag(c) == name)
      out.push_back(c);
  return out;
}
void remove(xmlNode *n) {
  xmlUnlinkNode(n);
  xmlFreeNode(n);
}
xmlNode *element(
    const char *name,
    std::initializer_list<std::pair<const char *, const char *>> attributes) {
  auto n = xmlNewNode(nullptr, BAD_CAST name);
  for (auto [k, v] : attributes)
    attr(n, k, v);
  return n;
}
void prepend(xmlNode *parent, const std::vector<xmlNode *> &nodes) {
  auto first = parent->children;
  for (auto *n : nodes) {
    if (first)
      xmlAddPrevSibling(first, n);
    else
      xmlAddChild(parent, n);
  }
}
fs::path resolve_relative(const fs::path &p, const fs::path &xml,
                          const fs::path &root) {
  auto a = xml.parent_path() / p, b = root / p;
  if (fs::exists(a))
    return a;
  if (fs::exists(b))
    return b;
  return a;
}
} // namespace
std::filesystem::path resolve_view_robot_xml(const fs::path &p,
                                             const fs::path &root) {
  auto mapped = remap(p);
  std::vector<fs::path> candidates{p, mapped};
  if (!p.is_absolute()) {
    candidates.push_back(root / p);
    candidates.push_back(root / p);
  }
  if (mapped != p) {
    candidates.push_back(root / mapped);
    candidates.push_back(root / mapped);
  }
  for (auto &candidate : candidates)
    if (fs::exists(candidate))
      return candidate;
  return candidates.back();
}
fs::path resolve_view_source_directory(const std::vector<fs::path> &paths,
                                       const fs::path &root) {
  std::vector<fs::path> candidates;
  for (auto path : paths) {
    if (path.empty())
      path = ".";
    auto mapped = remap(path);
    candidates.push_back(path);
    candidates.push_back(mapped);
    if (path.is_relative())
      candidates.push_back(root / path);
    if (mapped != path && mapped.is_relative())
      candidates.push_back(root / mapped);
  }
  for (auto &candidate : candidates)
    if (fs::exists(candidate) && fs::is_directory(candidate))
      return candidate;
  return {};
}
std::string normalize_view_scene_xml(const std::string &input,
                                     const fs::path &xml_path,
                                     const fs::path &root, bool insert_objects,
                                     bool normalize_scene) {
  if (!insert_objects && input.find("<include") != std::string::npos &&
      !std::regex_search(input, legacy))
    return input;
  std::string patched;
  size_t last = 0;
  for (auto i = std::sregex_iterator(input.begin(), input.end(), legacy);
       i != std::sregex_iterator(); ++i) {
    patched += input.substr(last, i->position() - last);
    patched += relative_from_root(absolute_target(i->str(), root), root);
    last = i->position() + i->length();
  }
  patched += input.substr(last);
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(
      xmlReadMemory(patched.data(), patched.size(), "viewer.xml", nullptr,
                    XML_PARSE_NONET | XML_PARSE_NOERROR | XML_PARSE_NOWARNING),
      xmlFreeDoc);
  if (!doc)
    return patched;
  auto top = xmlDocGetRootElement(doc.get());
  if (!top)
    return patched;
  auto compilers = children(top, "compiler");
  auto compiler = compilers.empty() ? nullptr : compilers.front();
  auto assets = children(top, "asset");
  for (auto type : {"mesh", "texture"}) {
    auto directory =
        compiler ? prop(compiler,
                        std::string(type) == "mesh" ? "meshdir" : "texturedir")
                 : "";
    fs::path base;
    if (!directory.empty())
      base = fs::path(directory).is_absolute()
                 ? fs::path(directory)
                 : resolve_relative(directory, xml_path, root);
    for (auto asset : assets)
      for (auto item : children(asset, type)) {
        auto file = prop(item, "file");
        if (file.empty())
          continue;
        fs::path path = file, target;
        if (path.is_absolute())
          target = path;
        else if (path.parent_path().empty() && !base.empty())
          target = base / path;
        else
          target = resolve_relative(path, xml_path, root);
        attr(item, "file", relative_from_root(target, root));
      }
  }
  if (compiler) {
    xmlUnsetProp(compiler, BAD_CAST "meshdir");
    xmlUnsetProp(compiler, BAD_CAST "texturedir");
  }
  auto worlds = children(top, "worldbody");
  if (normalize_scene && !worlds.empty()) {
    if (assets.empty()) {
      auto asset = xmlNewNode(nullptr, BAD_CAST "asset");
      xmlAddPrevSibling(worlds[0], asset);
      assets.push_back(asset);
    }
    std::set<std::string> textures{
        "skybox",         "texplane",        "groundplane",         "h2_skybox",
        "h2_groundplane", "retarget_skybox", "retarget_groundplane"},
        materials{"matplane", "MatPlane", "groundplane", "h2_groundplane",
                  "retarget_groundplane"};
    for (auto asset : assets) {
      for (auto n : children(asset, "texture"))
        if (textures.contains(prop(n, "name")))
          remove(n);
      for (auto n : children(asset, "material"))
        if (materials.contains(prop(n, "name")))
          remove(n);
    }
    for (auto world : worlds) {
      for (auto n : children(world, "light"))
        remove(n);
      for (auto n : children(world, "geom"))
        if (prop(n, "type") == "plane")
          remove(n);
    }
    prepend(assets[0], {element("texture", {{"type", "skybox"},
                                            {"builtin", "flat"},
                                            {"rgb1", "0 0 0"},
                                            {"rgb2", "0 0 0"},
                                            {"width", "512"},
                                            {"height", "3072"}}),
                        element("texture", {{"type", "2d"},
                                            {"name", "groundplane"},
                                            {"builtin", "checker"},
                                            {"mark", "edge"},
                                            {"rgb1", "0.2 0.3 0.4"},
                                            {"rgb2", "0.1 0.2 0.3"},
                                            {"markrgb", "0.8 0.8 0.8"},
                                            {"width", "300"},
                                            {"height", "300"}}),
                        element("material", {{"name", "groundplane"},
                                             {"texture", "groundplane"},
                                             {"texuniform", "true"},
                                             {"texrepeat", "5 5"},
                                             {"reflectance", "0.2"}})});
    prepend(worlds[0], {element("geom", {{"name", "floor"},
                                         {"type", "plane"},
                                         {"pos", "0 0 0"},
                                         {"size", "0 0 0.05"},
                                         {"material", "groundplane"},
                                         {"contype", "15"},
                                         {"conaffinity", "15"}}),
                        element("light", {{"pos", "1 0 3.5"},
                                          {"dir", "0 0 -1"},
                                          {"directional", "true"}})});
  }
  auto buffer = xmlBufferCreate();
  xmlNodeDump(buffer, doc.get(), top, 0, 0);
  std::string out(reinterpret_cast<const char *>(xmlBufferContent(buffer)),
                  xmlBufferLength(buffer));
  xmlBufferFree(buffer);
  return out;
}

namespace {
std::string dump_xml(xmlDoc *doc, xmlNode *node) {
  auto *buffer = xmlBufferCreate();
  xmlNodeDump(buffer, doc, node, 0, 0);
  std::string out(reinterpret_cast<const char *>(xmlBufferContent(buffer)),
                  xmlBufferLength(buffer));
  xmlBufferFree(buffer);
  return out;
}
std::vector<double> numbers(const std::string &text) {
  std::istringstream in(text);
  std::vector<double> out;
  std::string token;
  while (in >> token) {
    size_t n = 0;
    auto v = std::stod(token, &n);
    if (n != token.size())
      throw Error("ValueError", "invalid float value: " + token);
    out.push_back(v);
  }
  return out;
}
std::string format_numbers(const std::vector<double> &v, int precision) {
  std::ostringstream out;
  out << std::setprecision(precision);
  for (size_t i = 0; i < v.size(); ++i) {
    if (i)
      out << ' ';
    out << v[i];
  }
  return out.str();
}
} // namespace
std::string
all_view_scene_xml(const std::vector<std::pair<std::string, fs::path>> &entries,
                   const fs::path &root) {
  std::string initial =
      "<mujoco model=\"all_supported_retarget\"><compiler "
      "angle=\"radian\"/><option timestep=\"0.002\"/><worldbody/></mujoco>";
  auto normalized = normalize_view_scene_xml(initial, root / "scene.xml", root);
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(
      xmlReadMemory(normalized.data(), normalized.size(), nullptr, nullptr,
                    XML_PARSE_NONET),
      xmlFreeDoc);
  auto *top = xmlDocGetRootElement(doc.get()),
       *asset = children(top, "asset")[0],
       *world = children(top, "worldbody")[0];
  for (auto *material : children(asset, "material"))
    if (prop(material, "name") == "groundplane")
      attr(material, "texrepeat", "8 8");
  for (auto *geom : children(world, "geom")) {
    attr(geom, "contype", "0");
    attr(geom, "conaffinity", "0");
  }
  for (const auto &[prefix, path] : entries) {
    std::ifstream in(path);
    if (!in)
      throw Error("FileNotFoundError", path.string());
    std::string text{std::istreambuf_iterator<char>(in), {}};
    text = normalize_view_scene_xml(text, path, root, true, false);
    std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> sub(
        xmlReadMemory(text.data(), text.size(), nullptr, nullptr,
                      XML_PARSE_NONET),
        xmlFreeDoc);
    if (!sub)
      throw Error("ParseError", "Cannot parse robot XML: " + path.string());
    auto *subroot = xmlDocGetRootElement(sub.get());
    auto worlds = children(subroot, "worldbody");
    if (!worlds.empty()) {
      for (auto *light : children(worlds[0], "light"))
        remove(light);
      for (auto *geom : children(worlds[0], "geom"))
        if (prop(geom, "type") == "plane")
          remove(geom);
    }
    for (const char *name :
         {"actuator", "sensor", "contact", "equality", "tendon", "keyframe"}) {
      auto v = children(subroot, name);
      if (!v.empty())
        remove(v[0]);
    }
    std::set<std::string> known;
    std::function<void(xmlNode *, const std::function<void(xmlNode *)> &)>
        walk = [&](xmlNode *node, const std::function<void(xmlNode *)> &fn) {
          fn(node);
          for (auto *c = node->children; c; c = c->next)
            if (c->type == XML_ELEMENT_NODE)
              walk(c, fn);
        };
    walk(subroot, [&](xmlNode *n) {
      auto name = prop(n, "name");
      if (!name.empty())
        known.insert(name);
      auto cls = prop(n, "class");
      if (tag(n) == "default" && !cls.empty())
        known.insert(cls);
    });
    walk(subroot, [&](xmlNode *n) {
      auto name = prop(n, "name");
      if (!name.empty())
        attr(n, "name", prefix + "_" + name);
      auto cls = prop(n, "class");
      if (tag(n) == "default" && !cls.empty())
        attr(n, "class", prefix + "_" + cls);
      for (const char *key :
           {"mesh", "material", "texture", "class", "childclass", "joint",
            "joint1", "joint2", "body", "body1", "body2", "geom", "geom1",
            "geom2", "site", "site1", "site2", "tendon", "actuator"}) {
        auto value = prop(n, key);
        if (!value.empty() && known.contains(value))
          attr(n, key, prefix + "_" + value);
      }
    });
    for (auto *subasset : children(subroot, "asset"))
      for (auto *c = subasset->children; c; c = c->next)
        if (c->type == XML_ELEMENT_NODE)
          xmlAddChild(asset, xmlDocCopyNode(c, doc.get(), 1));
    for (auto *defaults : children(subroot, "default"))
      xmlAddPrevSibling(world, xmlDocCopyNode(defaults, doc.get(), 1));
    if (worlds.empty())
      throw Error("ValueError", "Robot XML has no worldbody: " + path.string());
    for (auto *c = worlds[0]->children; c; c = c->next)
      if (c->type == XML_ELEMENT_NODE)
        xmlAddChild(world, xmlDocCopyNode(c, doc.get(), 1));
  }
  return dump_xml(doc.get(), top);
}
ViewObjectXml view_object_xml_fragments(const fs::path &path, int object_id,
                                        const std::string &role, double alpha,
                                        double mesh_scale) {
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(
      xmlReadFile(path.c_str(), nullptr, XML_PARSE_NONET), xmlFreeDoc);
  if (!doc)
    throw Error("ParseError", "Cannot parse object XML: " + path.string());
  auto *root = xmlDocGetRootElement(doc.get());
  auto compiler = children(root, "compiler");
  std::string meshdir = compiler.empty() ? "" : prop(compiler[0], "meshdir");
  ViewObjectXml result;
  result.prefix = "source_object_" + std::to_string(object_id) + "_" + role +
                  "_" + path.stem().string() + "_";
  std::map<std::string, std::map<std::string, std::string>> names{
      {"mesh", {}}, {"material", {}}, {"texture", {}}};
  auto assets = children(root, "asset");
  if (!assets.empty())
    for (auto *node = assets[0]->children; node; node = node->next) {
      if (node->type != XML_ELEMENT_NODE)
        continue;
      auto name = prop(node, "name"), kind = tag(node);
      if (!name.empty()) {
        if (names.contains(kind))
          names[kind][name] = result.prefix + name;
        attr(node, "name", result.prefix + name);
      }
      auto file = prop(node, "file");
      if (kind == "mesh" && !file.empty()) {
        fs::path mesh = file;
        if (!mesh.is_absolute()) {
          auto candidate = path.parent_path() / meshdir / mesh;
          mesh = fs::weakly_canonical(
              fs::exists(candidate) ? candidate : path.parent_path() / mesh);
        }
        attr(node, "file", mesh.string());
        auto scale = prop(node, "scale");
        auto values = numbers(scale.empty() ? "1 1 1" : scale);
        if (values.size() == 1)
          values.resize(3, values[0]);
        if (values.size() > 3)
          values.resize(3);
        for (auto &x : values)
          x *= mesh_scale;
        attr(node, "scale", format_numbers(values, 8));
      }
      result.asset_xml += dump_xml(doc.get(), node) + "\n";
    }
  auto worlds = children(root, "worldbody");
  if (worlds.empty())
    throw Error("ValueError", "Object XML has no worldbody: " + path.string());
  for (auto *body = worlds[0]->children; body; body = body->next) {
    if (body->type != XML_ELEMENT_NODE)
      continue;
    bool hasfree = !children(body, "freejoint").empty();
    for (auto *joint : children(body, "joint"))
      hasfree |= prop(joint, "type") == "free";
    if (!hasfree) {
      auto name = prop(body, "name");
      if (name.empty())
        name = "object";
      auto *joint = element("freejoint", {});
      attr(joint, "name", name + "_freejoint");
      xmlNode *first = body->children;
      while (first && first->type != XML_ELEMENT_NODE)
        first = first->next;
      if (!first)
        xmlAddChild(body, joint);
      else if (tag(first) == "inertial")
        xmlAddNextSibling(first, joint);
      else
        xmlAddPrevSibling(first, joint);
    }
    std::function<void(xmlNode *)> visit = [&](xmlNode *node) {
      auto name = prop(node, "name");
      if (!name.empty())
        attr(node, "name", result.prefix + name);
      for (const auto &[key, map] : names) {
        auto ref = prop(node, key.c_str());
        auto it = map.find(ref);
        if (it != map.end())
          attr(node, key.c_str(), it->second);
      }
      auto kind = tag(node);
      if (result.freejoint_name.empty() &&
          (kind == "freejoint" ||
           (kind == "joint" && prop(node, "type") == "free")))
        result.freejoint_name = prop(node, "name");
      if (kind == "geom") {
        auto rgba = prop(node, "rgba");
        if (!rgba.empty()) {
          auto v = numbers(rgba);
          if (v.size() == 4) {
            v[3] = std::min(v[3], alpha);
            attr(node, "rgba", format_numbers(v, 6));
          }
        }
      }
      for (auto *child = node->children; child; child = child->next)
        if (child->type == XML_ELEMENT_NODE)
          visit(child);
    };
    visit(body);
    result.body_xml += dump_xml(doc.get(), body) + "\n";
  }
  return result;
}
ViewObjectXml view_obj_geometry_fragment(const fs::path &mesh,
                                         const std::string &prefix, int mesh_id,
                                         double alpha) {
  ViewObjectXml result;
  result.prefix = prefix;
  result.freejoint_name = prefix + "_freejoint";
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(xmlNewDoc(BAD_CAST "1.0"),
                                                     xmlFreeDoc);
  auto *root = xmlNewNode(nullptr, BAD_CAST "wrapper");
  xmlDocSetRootElement(doc.get(), root);
  auto *asset = xmlNewChild(root, nullptr, BAD_CAST "mesh", nullptr);
  auto mesh_name = "source_object_mesh_" + std::to_string(mesh_id);
  attr(asset, "name", mesh_name);
  attr(asset, "file", mesh.generic_string());
  result.asset_xml = dump_xml(doc.get(), asset);
  auto *body = xmlNewChild(root, nullptr, BAD_CAST "body", nullptr);
  attr(body, "name", prefix);
  attr(body, "pos", "0 0 0");
  auto *joint = xmlNewChild(body, nullptr, BAD_CAST "freejoint", nullptr);
  attr(joint, "name", result.freejoint_name);
  auto *geom = xmlNewChild(body, nullptr, BAD_CAST "geom", nullptr);
  attr(geom, "name", prefix + "_geom");
  attr(geom, "type", "mesh");
  attr(geom, "mesh", mesh_name);
  std::ostringstream rgba;
  rgba << "0.58 0.48 0.32 " << std::fixed << std::setprecision(4) << alpha;
  attr(geom, "rgba", rgba.str());
  attr(geom, "contype", "0");
  attr(geom, "conaffinity", "0");
  result.body_xml = dump_xml(doc.get(), body);
  return result;
}
std::string insert_view_object_xml(const std::string &text,
                                   const ViewObjectXml &object) {
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(
      xmlReadMemory(text.data(), text.size(), nullptr, nullptr,
                    XML_PARSE_NONET),
      xmlFreeDoc);
  if (!doc)
    throw Error("ParseError",
                "Cannot parse robot XML for source object insertion");
  auto *root = xmlDocGetRootElement(doc.get());
  auto worlds = children(root, "worldbody"), assets = children(root, "asset");
  if (worlds.empty())
    throw Error("ValueError",
                "Robot XML has no worldbody for source object insertion.");
  if (assets.empty()) {
    auto *a = xmlNewNode(nullptr, BAD_CAST "asset");
    xmlAddPrevSibling(worlds[0], a);
    assets.push_back(a);
  }
  for (const auto &[content, parent] :
       std::vector<std::pair<std::string, xmlNode *>>{
           {object.asset_xml, assets[0]}, {object.body_xml, worlds[0]}}) {
    auto wrapped = "<wrapper>" + content + "</wrapper>";
    std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> fragment(
        xmlReadMemory(wrapped.data(), wrapped.size(), nullptr, nullptr,
                      XML_PARSE_NONET),
        xmlFreeDoc);
    if (!fragment)
      throw Error("ParseError", "Cannot parse object fragment");
    for (auto *node = xmlDocGetRootElement(fragment.get())->children; node;
         node = node->next)
      if (node->type == XML_ELEMENT_NODE)
        xmlAddChild(parent, xmlDocCopyNode(node, doc.get(), 1));
  }
  return dump_xml(doc.get(), root);
}
} // namespace umr
