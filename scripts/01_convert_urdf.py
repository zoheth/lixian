#!/usr/bin/env python3
"""步骤2a: 把上游 URDF 转成 MuJoCo MJCF 草稿。

- 复制 STL 网格到 models/assets/
- 改写 package:// 路径为裸文件名, 注入 <mujoco><compiler> 块让 MuJoCo 能加载
- 用 MuJoCo 导入 URDF, 导出 MJCF 到 models/rebot_arm_raw.xml
- 打印模型信息验证(关节/几何/惯量)
作动器/阻尼/限位 在步骤2b 手工补; 此处只把几何与运动学正确搬过来。
"""
import re
import shutil
from pathlib import Path

import mujoco
from reBotArm_control_py.kinematics import _get_default_urdf_path

PROJ = Path(__file__).resolve().parents[1]
urdf_src = Path(_get_default_urdf_path())
mesh_src = urdf_src.parents[1] / "meshes"
assets = PROJ / "models" / "assets"
assets.mkdir(parents=True, exist_ok=True)

# 1) 复制网格
stls = sorted(mesh_src.glob("*.STL"))
for s in stls:
    shutil.copy(s, assets / s.name)
print(f"复制 {len(stls)} 个网格 -> {assets}")

# 2) 改写 URDF: package://xxx/meshes/Y.STL -> Y.STL; 注入 mujoco 编译块
text = urdf_src.read_text()
text = re.sub(r'package://[^"]*?/meshes/', '', text)
inject = (f'\n  <mujoco>\n'
          f'    <compiler meshdir="{assets}" balanceinertia="true" '
          f'discardvisual="false" fusestatic="false"/>\n  </mujoco>\n')
text = re.sub(r'(<robot\b[^>]*>)', r'\1' + inject, text, count=1)

tmp_urdf = PROJ / "models" / "_rebot_fixed.urdf"
tmp_urdf.write_text(text)
print(f"写入临时 URDF -> {tmp_urdf}")

# 3) MuJoCo 导入 + 导出 MJCF
m = mujoco.MjModel.from_xml_path(str(tmp_urdf))
out = PROJ / "models" / "rebot_arm_raw.xml"
err = mujoco.mj_saveLastXML(str(out), m)
if err:
    print("saveLastXML 警告:", err)
print(f"导出 MJCF -> {out}\n")

# 4) 验证信息
print("=" * 50)
print(f"  nq={m.nq}  nv={m.nv}  njnt={m.njnt}  nbody={m.nbody}  nmesh={m.nmesh}  nu={m.nu}")
print("  关节:")
for j in range(m.njnt):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    jtype = ["free", "ball", "slide", "hinge"][m.jnt_type[j]]
    rng = m.jnt_range[j]
    import numpy as np
    print(f"    {name:10s} type={jtype:6s} range=[{np.degrees(rng[0]):7.1f},{np.degrees(rng[1]):7.1f}]deg "
          f"limited={bool(m.jnt_limited[j])}")
total_mass = sum(m.body_mass)
print(f"  总质量(含base): {total_mass:.3f} kg  作动器数 nu={m.nu}")
print("=" * 50)
