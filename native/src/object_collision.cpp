#include "umr/object_collision.hpp"
#include "umr/object_xml.hpp"
#include <iostream>
#include <libxml/parser.h>
#include <unistd.h>
namespace umr {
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
xmlNode *child(xmlNode *n, const char *k) {
  for (auto c = n->children; c; c = c->next)
    if (named(c, k))
      return c;
  return nullptr;
}
std::string name(const mjModel *m, mjtObj t, int i) {
  auto p = mj_id2name(m, t, i);
  return p ? p : "";
}
std::string label(const mjModel *m, int g) {
  auto s =
      name(m, mjOBJ_GEOM, g) + " " + name(m, mjOBJ_BODY, m->geom_bodyid[g]);
  for (char &c : s)
    c = std::tolower(static_cast<unsigned char>(c));
  auto a = s.find_first_not_of(' '), b = s.find_last_not_of(' ');
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
double number(const Value &v, const char *k) {
  auto p = v.find(k);
  return !p ? 0 : p->kind == Value::Kind::Float ? p->real : std::stod(p->text);
}
} // namespace
std::unique_ptr<OwnedObjectCollision>
build_object_collision(const std::filesystem::path &robot,
                       const ObjectSource *source, const mjModel *main,
                       Value &args) {
  auto hard = args.find("robot_object_hard_constraint");
  if (!(hard && hard->truth()) &&
      number(args, "robot_object_penetration_soft_cost") <= 0)
    return {};
  auto disable = [&](const std::string &message) {
    std::cout << "[HumanoidRetarget][RobotObjectPenetration][WARN] " << message
              << '\n';
    args.set("robot_object_hard_constraint", Value::logical(false));
    args.set("robot_object_penetration_soft_cost", Value::floating(0));
  };
  if (!source) {
    disable("no object source; disabling robot-object penetration terms.");
    return {};
  }
  auto path = std::filesystem::path(source->metadata.find("path")->text);
  auto suffix = path.extension().string();
  for (char &c : suffix)
    c = std::tolower(static_cast<unsigned char>(c));
  if (suffix != ".xml") {
    disable("object path is not XML: " + path.string() +
            "; disabling robot-object penetration terms.");
    return {};
  }
  std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> r(
      xmlReadFile(robot.c_str(), nullptr, XML_PARSE_NONET), xmlFreeDoc),
      o(xmlReadFile(path.c_str(), nullptr, XML_PARSE_NONET), xmlFreeDoc);
  if (!r || !o)
    throw Error("ParseError", "Cannot load object/robot XML");
  auto rr = xmlDocGetRootElement(r.get()), oo = xmlDocGetRootElement(o.get());
  prepare_object_xml(rr, robot, 1);
  prepare_object_xml(oo, path, number(source->metadata, "retarget_mesh_scale"));
  auto ra = child(rr, "asset");
  if (!ra)
    ra = xmlNewChild(rr, nullptr, BAD_CAST "asset", nullptr);
  auto rw = child(rr, "worldbody");
  if (!rw)
    rw = xmlNewChild(rr, nullptr, BAD_CAST "worldbody", nullptr);
  for (auto n = oo->children; n; n = n->next) {
    if (named(n, "asset")) {
      for (auto c = n->children; c; c = c->next)
        if (c->type == XML_ELEMENT_NODE)
          xmlAddChild(ra, xmlDocCopyNode(c, r.get(), 1));
    } else if (named(n, "worldbody")) {
      for (auto c = n->children; c; c = c->next)
        if (c->type == XML_ELEMENT_NODE) {
          auto copy = xmlDocCopyNode(c, r.get(), 1);
          bool free = child(copy, "freejoint");
          for (auto j = copy->children; j; j = j->next)
            if (named(j, "joint") && attr(j, "type") == "free")
              free = true;
          if (!free) {
            auto j = xmlNewNode(nullptr, BAD_CAST "freejoint");
            auto n = attr(copy, "name", "object") + "_freejoint";
            xmlSetProp(j, BAD_CAST "name", BAD_CAST n.c_str());
            if (copy->children)
              xmlAddPrevSibling(copy->children, j);
            else
              xmlAddChild(copy, j);
          }
          xmlAddChild(rw, copy);
        }
    }
  }
  auto pattern =
      (robot.parent_path() / "umr_object_collision_XXXXXX.xml").string();
  std::vector<char> tmp(pattern.begin(), pattern.end());
  tmp.push_back(0);
  int fd = mkstemps(tmp.data(), 4);
  if (fd < 0)
    throw Error("OSError", "Cannot create object collision MJCF");
  close(fd);
  struct Cleanup {
    const char *p;
    ~Cleanup() { unlink(p); }
  } cleanup{tmp.data()};
  if (xmlSaveFormatFileEnc(tmp.data(), r.get(), "UTF-8", 0) < 0)
    throw Error("OSError", "Cannot write collision MJCF");
  char error[4096] = {};
  auto out = std::make_unique<OwnedObjectCollision>();
  out->model.reset(mj_loadXML(tmp.data(), nullptr, error, sizeof(error)));
  if (!out->model)
    throw Error("ValueError", error);
  auto m = out->model.get();
  int qadr = -1;
  for (int j = 0; j < m->njnt; ++j)
    if (m->jnt_type[j] == mjJNT_FREE && m->jnt_qposadr[j] >= main->nq) {
      qadr = m->jnt_qposadr[j];
      break;
    }
  if (qadr < 0) {
    disable("no appended object freejoint found in " + path.string() +
            "; disabling robot-object penetration terms.");
    return {};
  }
  out->data.reset(mj_makeData(m));
  auto &cache = out->cache;
  cache.model = m;
  cache.data = out->data.get();
  cache.robot_nq = main->nq;
  cache.robot_nv = main->nv;
  cache.object_qadr = qadr;
  for (int g = 0; g < main->ngeom && g < m->ngeom; ++g) {
    auto l = label(main, g);
    if (name(main, mjOBJ_BODY, main->geom_bodyid[g]) != "world" &&
        l.find("floor") == std::string::npos &&
        l.find("ground") == std::string::npos &&
        main->geom_type[g] != mjGEOM_PLANE &&
        (main->geom_contype[g] || main->geom_conaffinity[g]))
      cache.geometry.robot_geoms.push_back(g);
  }
  for (int g = main->ngeom; g < m->ngeom; ++g)
    if (m->geom_type[g] != mjGEOM_PLANE &&
        (m->geom_group[g] == 3 || m->geom_contype[g] || m->geom_conaffinity[g]))
      cache.geometry.ground_geoms.push_back(g);
  for (int g = 0; g < m->ngeom; ++g)
    cache.geometry.labels.push_back(label(m, g));
  if (cache.geometry.robot_geoms.empty() ||
      cache.geometry.ground_geoms.empty()) {
    disable(
        "robot_geoms=" + std::to_string(cache.geometry.robot_geoms.size()) +
        " object_geoms=" + std::to_string(cache.geometry.ground_geoms.size()) +
        "; disabling robot-object penetration terms.");
    return {};
  }
  return out;
}
} // namespace umr
