#include <cmath>
#include <cstring>
#include <iostream>
#include <mujoco/mujoco.h>
int main() {
  constexpr const char *xml =
      "<mujoco><worldbody><body pos='0 0 1'><joint type='hinge' axis='0 1 "
      "0'/><geom type='sphere' size='.1' mass='1'/><site pos='1 0 "
      "0'/></body></worldbody></mujoco>";
  mjVFS vfs;
  mj_defaultVFS(&vfs);
  if (mj_addBufferVFS(&vfs, "probe.xml", xml,
                      static_cast<int>(std::strlen(xml))))
    return 2;
  char error[1024]{};
  mjModel *model = mj_loadXML("probe.xml", &vfs, error, sizeof(error));
  mj_deleteVFS(&vfs);
  if (!model) {
    std::cerr << error << '\n';
    return 3;
  }
  mjData *data = mj_makeData(model);
  data->qpos[0] = 0.0;
  mj_forward(model, data);
  const bool ok = data->site_xpos[0] == 1.0 && data->site_xpos[1] == 0.0 &&
                  data->site_xpos[2] == 1.0;
  std::cout << "MuJoCo=" << mj_versionString() << " site=" << data->site_xpos[0]
            << ',' << data->site_xpos[1] << ',' << data->site_xpos[2] << '\n';
  mj_deleteData(data);
  mj_deleteModel(model);
  return ok ? 0 : 4;
}
