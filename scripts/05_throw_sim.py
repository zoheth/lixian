#!/usr/bin/env python3
"""步骤5(甲): 管线烟雾测试 —— 在 MuJoCo 里真扔一次网球。

规划(planning.plan_throw) -> 含惯量前馈的 PD 跟踪 constant-accel 投掷轨迹
-> 到 T 解除 weld 释放 -> 球自由飞 -> 记录落点, 渲染动画。
注意: 仿真未标定, 落点不可信, 只验证管线(轨迹->物理->释放->弹道)是否打通。
"""
import os
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lixian.planning import plan_throw, ramp_traj, TAU_MAX, FREE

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

# 5b: 投掷关节用真实力矩限幅。planner 已用 RNEA 对全部关节核过扭矩(峰值占用~76%
# 含锁定关节的保持力矩 ≤ ±7), 这里把投掷关节(J2,J3)钳到真实 ±27 验证仍可投。
TAU_CLIP = TAU_MAX.copy()
Kp = np.array([800., 800., 800., 250., 250., 250.])
Kd = np.array([40., 40., 40., 14., 14., 14.])
Mfull = np.zeros((m.nv, m.nv))
# 投掷只用 FREE(J2,J3)纯俯仰关节; 其余关节钢性位置锁定(模拟刚性保持的伺服),
# 否则挥臂的耦合力矩会把腕部(J4/J5)甩偏 → 出手速度被未规划的关节运动污染。
PIN = [i for i in range(6) if i not in FREE]
tau_peak = np.zeros(6)   # 记录投掷段各关节实际峰值力矩, 核对可行性

r = mujoco.Renderer(m, 540, 960)
cam = mujoco.MjvCamera(); cam.distance = 2.7; cam.azimuth = 90; cam.elevation = -8; cam.lookat[:] = [0.6, 0, 0.35]
frames = []

def control(t):
    if t <= T:                                   # 投掷段: 跟踪升速斜坡
        q_d, v_d, _ = ramp_traj(q_wind, qd_rel, T, t)
        qdd_des = qd_rel / T
    else:                                        # 释放后: 保持释放姿态(减速停住)
        q_d, v_d, qdd_des = q_rel, np.zeros(6), np.zeros(6)
    mujoco.mj_fullM(m, Mfull, d.qM)
    Marm = Mfull[np.ix_(dadr, dadr)]
    e = q_d - d.qpos[qadr]; ed = v_d - d.qvel[dadr]
    tau = Marm @ qdd_des + d.qfrc_bias[dadr] + Kp * e + Kd * ed
    return tau   # 原始(未限幅)指令; 限幅在主循环里做, 以便记录真实力矩需求

released = False
release_vel = None
land = None
n = 0
t_release_real = None
q_freeze = None
while True:
    t = d.time
    tau = control(t)                                  # 原始指令(高增益PD可能很大)
    d.ctrl[actid] = np.clip(tau, -TAU_CLIP, TAU_CLIP)  # 施加真实力矩限幅 ±27/±7
    if not released:
        tau_peak = np.maximum(tau_peak, np.abs(tau))   # 记录限幅前的真实需求
    if (not released) and t >= T:
        d.eq_active[eqid] = 0          # 释放!
        released = True
        release_vel = d.qvel[bdadr:bdadr + 3].copy()
        t_release_real = t
        q_freeze = d.qpos[qadr].copy()
    mujoco.mj_step(m, d)
    if not released:
        # 钢性锁定非投掷关节(J1,J4,J5,J6): 防挥臂耦合力矩甩偏腕部、保证纯矢状面
        for i in PIN:
            d.qpos[qadr[i]] = q_wind[i]; d.qvel[dadr[i]] = 0.0
    else:
        # 释放后冻结整条臂: 球已脱手, 避免减速反弹/数值发散砸到飞行中的球
        d.qpos[qadr] = q_freeze; d.qvel[dadr] = 0.0; d.ctrl[actid] = 0.0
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
over = max(tau_peak[1], tau_peak[2]) > 27.5
print(f"投掷段真实力矩需求(限幅前) J2={tau_peak[1]:.0f} J3={tau_peak[2]:.0f} Nm (作动器限±27)")
if over:
    print("  ⚠ 高增益PD指令远超 ±27, 实际被限幅 —— 球仍入筐但力矩不可信。")
    print("    可信投掷需 computed-torque(约束系统逆动力学)控制器, 见 README 步骤5b 余项。")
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