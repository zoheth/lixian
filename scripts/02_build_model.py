#!/usr/bin/env python3
"""步骤2b: 在 MJCF 草稿上补全物理要素, 产出 models/rebot_arm.xml。

加入:
  - <option>: 时间步/积分器/重力
  - <default><joint>: 阻尼 + 电枢惯量(QDD 反射惯量, 占位值, 步骤4 用真机标定)
  - <actuator>: 6 个力矩电机, ctrlrange=±force; 关节自带 actuatorfrcrange 会硬性限幅
然后加载验证: nu=6, 跑自由下落 + 单关节施矩, 确认物理正常、不发散。
"""
from pathlib import Path
import numpy as np
import mujoco

PROJ = Path(__file__).resolve().parents[1]
raw = (PROJ / "models" / "rebot_arm_raw.xml").read_text()

# 关节名(注意上游把 joint3 拼成了 join3) + 力矩上限
JOINTS = [("joint1", 27), ("joint2", 27), ("join3", 27),
          ("joint4", 7), ("joint5", 7), ("joint6", 7)]

option_block = (
    '  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>\n'
    '  <default>\n'
    '    <joint damping="0.1" armature="0.01"/>\n'   # 占位: 步骤4 标定
    '  </default>\n'
)
actuator_block = "  <actuator>\n" + "".join(
    f'    <motor name="m_{j}" joint="{j}" ctrlrange="{-f} {f}"/>\n' for j, f in JOINTS
) + "  </actuator>\n"

# 注入: option/default 接在 <compiler.../> 后; actuator 放在 </mujoco> 前
import re
xml = re.sub(r'(<compiler\b[^>]*/>\n)', r'\1' + option_block, raw, count=1)
xml = xml.replace("</mujoco>", actuator_block + "</mujoco>")

out = PROJ / "models" / "rebot_arm.xml"
out.write_text(xml)
print(f"写出 -> {out}")

# ── 验证 ──────────────────────────────────────────────────────────────
m = mujoco.MjModel.from_xml_path(str(out))
d = mujoco.MjData(m)
print(f"加载 OK: nq={m.nq} nv={m.nv} nu={m.nu}")
print("作动器:", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)])

# 测试1: 自由下落(零控制), 重力下关节应缓慢运动且不发散
mujoco.mj_resetData(m, d)
for _ in range(500):
    mujoco.mj_step(m, d)
print(f"自由下落 1s 后 qpos(deg)={np.round(np.degrees(d.qpos),1)}  发散?{'是' if not np.all(np.isfinite(d.qpos)) else '否'}")

# 测试2: 给 joint2 施 +15 N·m, 应抬起且力矩被限幅在 ±27 内
mujoco.mj_resetData(m, d)
d.ctrl[1] = 15.0
for _ in range(500):
    mujoco.mj_step(m, d)
print(f"joint2 施 15N·m 1s 后 qpos[joint2]={np.degrees(d.qpos[1]):.1f}deg  actuator_force={d.actuator_force[1]:.2f}")
print(f"关节力矩上限(actuatorfrcrange) 生效检查: 末速 qvel(deg/s)={np.round(np.degrees(d.qvel),1)}")