#!/usr/bin/env python3
"""步骤6(乙): 在 MuJoCo 里回放 06_whip_plan.py 优化出的鞭式投掷, 渲染动画。

读取 models/whip_traj.npz(J2/J3/J4 的关节轨迹) -> 运动学回放(臂忠实复现优化轨迹,
球由 weld 带动) -> 到末端解 weld 释放 -> 球飞 -> 渲染 models/whip.gif + 蒙太奇。

注: 当前是运动学回放(忠实显示优化轨迹), 轨迹本身已是真力矩动力学优化的结果。
真实作动器下的力矩跟踪(computed-torque)校验留作后续。
"""
import os
os.environ["MUJOCO_GL"] = "egl"
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image

PROJ = Path(__file__).resolve().parents[1]
T = np.load(PROJ / "models" / "whip_traj.npz", allow_pickle=True)
qs, vs, dt = T["qs"], T["vs"], float(T["dt"])      # (N+1, 3) for J2,J3,J4
N = qs.shape[0] - 1

m = mujoco.MjModel.from_xml_path(str(PROJ / "models" / "scene.xml"))
m.opt.timestep = dt                                # 与 trajopt 步长对齐
d = mujoco.MjData(m)
ARM = ["joint1", "joint2", "join3", "joint4", "joint5", "joint6"]
qadr = np.array([m.joint(n).qposadr[0] for n in ARM])
dadr = np.array([m.joint(n).dofadr[0] for n in ARM])
ACT = [1, 2, 3]                                    # joint2, join3, joint4 在 ARM 中的下标
eqid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
bj = m.joint("ball_free"); bqadr = bj.qposadr[0]; bdadr = bj.dofadr[0]


def set_arm(i):
    q = np.zeros(6); v = np.zeros(6)
    q[ACT] = qs[i]; v[ACT] = vs[i]
    d.qpos[qadr] = q; d.qvel[dadr] = v


mujoco.mj_resetData(m, d)
set_arm(0); mujoco.mj_forward(m, d)
ee = d.body("end_link").xpos.copy(); R = d.body("end_link").xmat.reshape(3, 3)
d.qpos[bqadr:bqadr + 3] = ee + R @ np.array([0.03, 0, 0])     # 球放到夹爪处
d.qpos[bqadr + 3:bqadr + 7] = d.body("end_link").xquat
mujoco.mj_forward(m, d)

r = mujoco.Renderer(m, 540, 960)
cam = mujoco.MjvCamera()
cam.distance = 3.2; cam.azimuth = 90; cam.elevation = -6; cam.lookat[:] = [0.3, 0, 0.5]
frames = []

# 挥臂段: 运动学回放(每步设到优化轨迹, 球由 weld 带动随动)
for i in range(N + 1):
    set_arm(i)
    mujoco.mj_step(m, d)
    set_arm(i)                                     # 覆盖积分漂移, 锁死回放
    r.update_scene(d, cam); frames.append(Image.fromarray(r.render()))

# 释放: 解 weld, 冻结臂, 让球自由飞
d.eq_active[eqid] = 0
rel_vel = d.qvel[bdadr:bdadr + 3].copy()
q_freeze = d.qpos[qadr].copy()
for k in range(120):
    d.qpos[qadr] = q_freeze; d.qvel[dadr] = 0.0
    mujoco.mj_step(m, d)
    if k % 2 == 0:
        r.update_scene(d, cam); frames.append(Image.fromarray(r.render()))
    if d.qvel[bdadr + 2] < 0 and d.body("ball").xpos[2] < 0.05:
        break

print(f"释放球速率 = {np.linalg.norm(rel_vel):.2f} m/s  方向 {np.round(rel_vel,2)}")
gif = PROJ / "models" / "whip.gif"
frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(dt * 1000), loop=0)
print(f"动画({len(frames)}帧) -> {gif}")
idx = np.linspace(0, len(frames) - 1, 8).astype(int)
mont = Image.new("RGB", (frames[0].width * 4, frames[0].height * 2))
for k, i in enumerate(idx):
    mont.paste(frames[i].resize((frames[0].width, frames[0].height)),
               ((k % 4) * frames[0].width, (k // 4) * frames[0].height))
mont.save("/tmp/whip_montage.png")
print("蒙太奇 -> /tmp/whip_montage.png")