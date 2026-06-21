#!/usr/bin/env python3
"""在本机弹出 MuJoCo 交互式窗口, 实时循环播放投掷(可鼠标转视角)。

在你自己的终端运行(需要图形界面):
    cd ~/dev/lixian
    uv run python scripts/play_throw.py

窗口里: 机械臂蓄力->挥臂->释放->网球飞出, 落地后自动重来。
鼠标左键拖动转视角, 右键平移, 滚轮缩放。Esc/关闭窗口退出。
"""
import sys
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lixian.planning import plan_throw, ramp_traj, FREE

PROJ = Path(__file__).resolve().parents[1]
BIN_X = 1.2

plan = plan_throw(bin_x=BIN_X)
assert plan, "没找到可行投掷"
q_wind, q_rel, qd_rel, T = plan["q_wind"], plan["q_rel"], plan["qd_rel"], plan["T"]
print(f"投掷: 出手{plan['speed']:.2f}m/s 发射角{plan['launch_deg']:.0f}° 预测落点x≈{plan['land_x']:.2f}m")

m = mujoco.MjModel.from_xml_path(str(PROJ / "models" / "scene.xml"))
m.actuator_ctrllimited[:] = 0          # 烟雾测试: 理想化跟踪
m.jnt_actfrclimited[:] = 0
d = mujoco.MjData(m)

ARM = ["joint1", "joint2", "join3", "joint4", "joint5", "joint6"]
qadr = np.array([m.joint(n).qposadr[0] for n in ARM])
dadr = np.array([m.joint(n).dofadr[0] for n in ARM])
actid = np.array([m.actuator(f"m_{n}").id for n in ARM])
eqid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
bj = m.joint("ball_free"); bqadr = bj.qposadr[0]
Kp = np.array([800., 800., 800., 250., 250., 250.])
Kd = np.array([40., 40., 40., 14., 14., 14.])
SMOKE_TAU = np.full(6, 400.0)
Mfull = np.zeros((m.nv, m.nv))
PIN = [i for i in range(6) if i not in FREE]   # 非投掷关节钢性锁定


def reset():
    mujoco.mj_resetData(m, d)
    d.eq_active[eqid] = 1
    d.qpos[qadr] = q_wind
    mujoco.mj_forward(m, d)
    ee = d.body("end_link").xpos.copy(); R = d.body("end_link").xmat.reshape(3, 3)
    d.qpos[bqadr:bqadr + 3] = ee + R @ np.array([0.03, 0, 0])
    d.qpos[bqadr + 3:bqadr + 7] = d.body("end_link").xquat
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def control(t):
    if t <= T:
        q_d, v_d, _ = ramp_traj(q_wind, qd_rel, T, t); qdd = qd_rel / T
    else:
        q_d, v_d, qdd = q_rel, np.zeros(6), np.zeros(6)
    mujoco.mj_fullM(m, Mfull, d.qM)
    Marm = Mfull[np.ix_(dadr, dadr)]
    tau = Marm @ qdd + d.qfrc_bias[dadr] + Kp * (q_d - d.qpos[qadr]) + Kd * (v_d - d.qvel[dadr])
    return np.clip(tau, -SMOKE_TAU, SMOKE_TAU)


reset()
with mujoco.viewer.launch_passive(m, d) as viewer:
    viewer.cam.distance = 2.8; viewer.cam.azimuth = 90; viewer.cam.elevation = -10
    viewer.cam.lookat[:] = [0.6, 0, 0.35]
    t0 = time.time()
    cycle_start = d.time
    released = False
    q_freeze = None
    while viewer.is_running():
        tt = d.time - cycle_start
        d.ctrl[actid] = control(tt)
        if (not released) and tt >= T:
            d.eq_active[eqid] = 0; released = True
            q_freeze = d.qpos[qadr].copy()
        mujoco.mj_step(m, d)
        if not released:
            for i in PIN:                         # 锁定非投掷关节, 保证纯矢状面挥臂
                d.qpos[qadr[i]] = q_wind[i]; d.qvel[dadr[i]] = 0.0
        else:
            d.qpos[qadr] = q_freeze; d.qvel[dadr] = 0.0; d.ctrl[actid] = 0.0  # 释放后冻结臂
        viewer.sync()
        # 实时节奏
        time.sleep(max(0, d.time - (time.time() - t0)))
        # 一轮结束(球落地或超时)-> 停顿后重来
        if released and (tt > T + 2.5):
            time.sleep(0.6)
            reset(); released = False; cycle_start = d.time; t0 = time.time()