#!/usr/bin/env python3
"""步骤3: 生成 MuJoCo 场景 scene.xml = 机械臂 + 地面 + 网球(weld在夹爪) + 筐。

- include rebot_arm.xml
- 网球: freejoint 自由刚体, r=33mm m=57g, 初始放在零位末端处
- weld 把球焊到 end_link(抓握); 释放时运行期置 eq_active=0
- 筐: 静态盒(底+四壁), 放在 x=BIN_X
加载验证(nbody/neq/网球/筐) + 离屏渲染一张确认布局。
"""
from pathlib import Path
import numpy as np
import mujoco

PROJ = Path(__file__).resolve().parents[1]
BIN_X = 1.2          # 筐到基座水平距离 m
BALL_R, BALL_M = 0.033, 0.057

# 1) 取零位末端世界坐标 -> 放网球
m0 = mujoco.MjModel.from_xml_path(str(PROJ / "models" / "rebot_arm.xml"))
d0 = mujoco.MjData(m0)
mujoco.mj_forward(m0, d0)
ee = d0.body("end_link").xpos.copy()
print(f"零位末端世界坐标: {np.round(ee,3)}")
bx, by, bz = ee + np.array([0.03, 0, 0])      # 略偏出夹爪一点

scene = f"""<mujoco model="lixian_scene">
  <include file="rebot_arm.xml"/>

  <statistic center="0.4 0 0.3" extent="1.8"/>
  <visual>
    <global azimuth="130" elevation="-20" offwidth="1280" offheight="960"/>
    <quality shadowsize="4096"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.15 0.2"
             width="512" height="512" mark="edge" markrgb="0.8 0.8 0.8"/>
    <material name="grid" texture="grid" texrepeat="5 5" reflectance="0.1"/>
    <material name="ball_mat" rgba="0.75 0.95 0.15 1"/>
    <material name="bin_mat" rgba="0.55 0.45 0.35 1"/>
  </asset>

  <worldbody>
    <light name="top" pos="0.4 0 2.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="3 3 0.05" material="grid"/>

    <body name="ball" pos="{bx:.4f} {by:.4f} {bz:.4f}">
      <freejoint name="ball_free"/>
      <geom name="ball" type="sphere" size="{BALL_R}" mass="{BALL_M}"
            material="ball_mat" friction="0.8 0.01 0.0001"/>
    </body>

    <body name="bin" pos="{BIN_X} 0 0">
      <geom name="bin_base" type="box" size="0.13 0.13 0.008" pos="0 0 0.008" material="bin_mat"/>
      <geom name="bin_xp" type="box" size="0.008 0.13 0.08" pos="0.13 0 0.08" material="bin_mat"/>
      <geom name="bin_xn" type="box" size="0.008 0.13 0.08" pos="-0.13 0 0.08" material="bin_mat"/>
      <geom name="bin_yp" type="box" size="0.13 0.008 0.08" pos="0 0.13 0.08" material="bin_mat"/>
      <geom name="bin_yn" type="box" size="0.13 0.008 0.08" pos="0 -0.13 0.08" material="bin_mat"/>
    </body>
  </worldbody>

  <equality>
    <weld name="grasp" body1="ball" body2="end_link" solref="0.004 1" solimp="0.99 0.9999 0.0001"/>
  </equality>
</mujoco>
"""
out = PROJ / "models" / "scene.xml"
out.write_text(scene)
print(f"写出 -> {out}")

# 2) 验证
m = mujoco.MjModel.from_xml_path(str(out))
d = mujoco.MjData(m)
print(f"加载 OK: nbody={m.nbody} nq={m.nq} nv={m.nv} neq={m.neq} nu={m.nu}")
print(f"  网球 id={m.body('ball').id}  筐 id={m.body('bin').id}  weld eq id=0 active0={m.eq_active0[0]}")

# 球在夹爪: 静置几步看球是否跟随(weld 生效, 球不应掉地)
mujoco.mj_forward(m, d)
z0 = d.body("ball").xpos[2]
for _ in range(200):
    mujoco.mj_step(m, d)
z1 = d.body("ball").xpos[2]
print(f"  weld 测试: 球高 {z0:.3f} -> {z1:.3f} m (应基本不变, 说明被焊住没掉)")

# 3) 渲染
import os
os.environ["MUJOCO_GL"] = "egl"
r = mujoco.Renderer(m, 600, 800)
mujoco.mj_forward(m, d)
cam = mujoco.MjvCamera(); cam.distance = 2.4; cam.azimuth = 130; cam.elevation = -18; cam.lookat[:] = [0.55, 0, 0.25]
r.update_scene(d, cam)
from PIL import Image
Image.fromarray(r.render()).save("/tmp/rebot_scene.png")
print("渲染 -> /tmp/rebot_scene.png")