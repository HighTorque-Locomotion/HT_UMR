#pragma once
#include <filesystem>
#include <libxml/tree.h>
namespace umr {
void prepare_object_xml(xmlNode *, const std::filesystem::path &, double);
}
