#!/usr/bin/env python3
"""步骤5(甲/5b): 管线烟雾测试 —— 在 MuJoCo 里真扔一次网球。

规划(planning.plan_throw) -> **运动学回放**投掷斜坡(臂忠实复现规划轨迹)
-> 到 T 解除 weld 释放 -> 球自由飞 -> 记录落点, 渲染动画。

为什么运动学回放而非力矩跟踪: 烟雾测试要验证的是"释放+飞行"管线, 不是控制器。
高增益 PD 跟踪在出手段会因增益放大初始误差而剧烈甩动(限幅前指令~1000Nm), 看着
就不对。运动学回放让臂严格走规划轨迹(README 本意), 球在出手瞬间获得规划速度。
扭矩可行性已由 planner 用 RNEA 对全部关节核过(占用~76% ≤ ±27/±7); 真实作动器
下的可信跟踪(computed-torque)是 README 步骤5b 余项 / 步骤6 的事。
注意: 仿真未标定, 落点不可信, 只验证管线(轨迹->释放->弹道)是否打通。
"""
import os
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lixian.planning import plan_throw, ramp_traj

os.environ["MUJOCO_GL"] = "egl"
PROJ = Path(__file__).resolve().parents[1]
BIN_X = 1.2
DT_RENDER = 8

# ── 规划 ──────────────────────────────────────────────────────────────
plan = plan_throw(bin_x=BIN_X)
assert plan, "没找到可行投掷"
q_wind, q_rel, qd_rel, T = plan["q_wind"], plan["q_rel"], plan["qd_rel"], plan["T"]
print(f"规划: 释放姿态(deg)={np.round(np.degrees(q_rel),0)}  发射角={plan['launch_deg']:.0f}°")
print(f"      出手速度={plan['speed']:.2f} m/s  预测射程R={plan['R']:.2f}m  预测落点x={plan['land_x']:.2f}m")
print(f"      挥臂T={T:.2f}s  扭矩占用={plan['ratio']*100:.0f}%  释放点={np.round(plan['release_pos'],3)}")

# ── 加载场景 ──────────────────────────────────────────────────────────
m = mujoco.MjModel.from_xml_path(str(PROJ / "models" / "scene.xml"))
m.actuator_ctrllimited[:] = 0       # 烟雾测试: 关力矩硬限幅(理想化跟踪)
m.jnt_actfrclimited[:] = 0          # 真实限幅在标定后的步骤启用
d = mujoco.MjData(m)
ARM = ["joint1", "joint2", "join3", "joint4", "joint5", "joint6"]
qadr = np.array([m.joint(n).qposadr[0] for n in ARM])
dadr = np.array([m.joint(n).dofadr[0] for n in ARM])
actid = np.array([m.actuator(f"m_{n}").id for n in ARM])
eqid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
bj = m.joint("ball_free"); bqadr = bj.qposadr[0]; bdadr = bj.dofadr[0]

# 初始: 臂到蓄力位, 球放到夹爪处
mujoco.mj_resetData(m, d)
d.qpos[qadr] = q_wind
mujoco.mj_forward(m, d)
ee_x = d.body("end_link").xpos.copy()
ee_R = d.body("end_link").xmat.reshape(3, 3)
d.qpos[bqadr:bqadr + 3] = ee_x + ee_R @ np.array([0.03, 0, 0])
d.qpos[bqadr + 3:bqadr + 7] = d.body("end_link").xquat
d.qvel[:] = 0
mujoco.mj_forward(m, d)

r = mujoco.Renderer(m, 540, 960)
cam = mujoco.MjvCamera(); cam.distance = 2.7; cam.azimuth = 90; cam.elevation = -8; cam.lookat[:] = [0.6, 0, 0.35]
frames = []

released = False
release_vel = None
land = None
n = 0
t_release_real = None
q_freeze = None
while True:
    t = d.time
    if t <= T:
        # 运动学回放: 臂严格按规划斜坡走(忠实复现规划轨迹), 球由 weld 带动随动
        q_d, v_d, _ = ramp_traj(q_wind, qd_rel, T, t)
        d.qpos[qadr] = q_d; d.qvel[dadr] = v_d
    if (not released) and t >= T:
        d.eq_active[eqid] = 0          # 释放!
        released = True
        release_vel = d.qvel[bdadr:bdadr + 3].copy()
        t_release_real = t
        q_freeze = d.qpos[qadr].copy()
    if released:
        # 释放后冻结整条臂: 球已脱手, 臂不再扰动飞行中的球
        d.qpos[qadr] = q_freeze; d.qvel[dadr] = 0.0; d.ctrl[actid] = 0.0
    mujoco.mj_step(m, d)
    n += 1

    if n % DT_RENDER == 0:
        r.update_scene(d, cam); frames.append(Image.fromarray(r.render()))

    if released:
        bp = d.body("ball").xpos
        speed = np.linalg.norm(d.qvel[bdadr:bdadr + 3])
        # 球停稳即视为落定(地面 z≈0.033, 筐内落在筐底 z≈0.049, 统一用"停稳"判定)
        if (t - t_release_real) > 0.3 and speed < 0.1:
            land = bp.copy(); break
    if d.time > 4.0:
        break

# ── 结果 ──────────────────────────────────────────────────────────────
print("\n--- 仿真结果 ---")
print(f"释放时球速度(m/s)={np.round(release_vel,2)}  速率={np.linalg.norm(release_vel):.2f} (规划 {plan['speed']:.2f})")
print(f"扭矩可行性(planner RNEA, 全关节峰值): {plan['ratio']*100:.0f}% ≤ ±27/±7  ✓")
print("  注: 此处为运动学回放(理想化); 真实作动器下的可信跟踪=computed-torque, 见 README 步骤6。")
if land is not None:
    in_bin = abs(land[0] - BIN_X) < 0.13 and abs(land[1]) < 0.13 and land[2] > 0.04
    print(f"落点 x={land[0]:.2f} y={land[1]:.2f} z={land[2]:.2f} m  (预测 x≈{plan['land_x']:.2f})")
    print(f"筐在 x={BIN_X}: {'🎯 进筐!' if in_bin else '未进筐(管线已通, 标定后再准)'}")
else:
    print("未检测到落地(球未停稳或超时)")

gif = PROJ / "models" / "throw.gif"
frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(DT_RENDER * m.opt.timestep * 1000), loop=0)
print(f"动画({len(frames)}帧) -> {gif}")
# 给我看的: 6 帧蒙太奇
idx = np.linspace(0, len(frames) - 1, 6).astype(int)
mont = Image.new("RGB", (frames[0].width * 3, frames[0].height * 2))
for k, i in enumerate(idx):
    mont.paste(frames[i].resize((frames[0].width, frames[0].height)), ((k % 3) * frames[0].width, (k // 3) * frames[0].height))
mont.save("/tmp/throw_montage.png")
print("蒙太奇 -> /tmp/throw_montage.png")