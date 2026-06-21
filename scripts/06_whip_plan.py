#!/usr/bin/env python3
"""步骤6(甲): 鞭式投掷的力矩级轨迹优化(Crocoddyl)。

目标不是命中筐, 而是**像人一样、有动力学美感的鞭式投掷**——近端到远端依次发力
(肩→肘→腕)、能量沿链传递把球甩出。鞭式时序从"力矩受限下最大化末端释放速度"的
动力学最优控制里自然涌现, 不靠手工设计。

要点(踩坑后的定型):
- 矢状面三连杆 **J2(肩)/J3(肘)/J4(腕)**: 实测只有这三个是世界 y 轴俯仰关节(纯矢状面);
  J5 轴在 x-z 平面里, 一动就把球甩出侧向, 故锁掉。锁 J1/J5/J6。
- 起手 = 机械臂**零位**(home), 优化器自己引拍再前甩。
- 终端代价: 末端线速度朝前、压成大致平抛(重罚竖直分量); 出手点钉在身前伸展处
  (否则优化器会缩在底下后倒+肘下砸凑速度, 甚至在肩后出手)。
- 硬约束: 力矩箱 ±27/±27/±7(BoxFDDP); 关节角限位(barrier, 防腕部螺旋桨式狂转);
  末端离地。连续化(homotopy)逐步抬高速度目标, 避免坏局部最优。

输出轨迹 -> models/whip_traj.npz, 供 07_whip_play.py 回放渲染。
"""
import sys
from pathlib import Path
import numpy as np
import pinocchio as pin
import crocoddyl
from reBotArm_control_py.dynamics import load_dynamics_model

PROJ = Path(__file__).resolve().parents[1]
BALL = 0.057

# ── 模型: 全臂 + 球惯量挂末端, 再锁 J1/J5/J6 留 J2/J3/J4 三连杆 ───────────
full = load_dynamics_model()
fr = full.frames[full.getFrameId("end_link")]
full.appendBodyToJoint(fr.parentJoint, pin.Inertia(BALL, np.zeros(3), np.zeros((3, 3))), fr.placement)
lock = [full.getJointId(n) for n in ["joint1", "joint5", "joint6"]]
rmodel = pin.buildReducedModel(full, lock, np.zeros(full.nq))
rdata = rmodel.createData()
eid_r = rmodel.getFrameId("end_link")
NJ = rmodel.nv
q_lo, q_hi = rmodel.lowerPositionLimit.copy(), rmodel.upperPositionLimit.copy()
TAU = np.array([27., 27., 7.])              # J2,J3,J4 力矩上限
Z_CLEAR = 0.05                              # 末端离地最小高度

q_start = np.zeros(NJ)                      # 起手 = 机械臂零位(home)
x0 = np.concatenate([q_start, np.zeros(NJ)])

# ── Crocoddyl 最优控制 ───────────────────────────────────────────────
state = crocoddyl.StateMultibody(rmodel)
actuation = crocoddyl.ActuationModelFull(state)
nu = actuation.nu

# 终端速度: 朝前、压平(重罚竖直分量 → 大致平抛)
velAct = crocoddyl.ActivationModelWeightedQuad(np.array([1., 1., 3., 0., 0., 0.]))
velRes = crocoddyl.ResidualModelFrameVelocity(state, eid_r, pin.Motion.Zero(), pin.LOCAL_WORLD_ALIGNED, nu)
velCost = crocoddyl.CostModelResidual(state, velAct, velRes)

# 终端出手点: 钉在身前伸展处 → 逼整条链引拍伸展发力(否则后倒/肘下砸/肩后出手)
rel_pos = np.array([0.45, 0.0, 0.45])
posCost = crocoddyl.CostModelResidual(state, crocoddyl.ResidualModelFrameTranslation(state, eid_r, rel_pos, nu))

# 关节角限位 barrier(只限位置, 速度放开): 防腕部螺旋桨式绕过机械限位
vbig = np.full(NJ, 1e3)
stateBar = crocoddyl.CostModelResidual(
    state,
    crocoddyl.ActivationModelQuadraticBarrier(
        crocoddyl.ActivationBounds(np.r_[q_lo, -vbig], np.r_[q_hi, vbig])),
    crocoddyl.ResidualModelState(state, np.zeros(state.nx), nu))

# 末端离地 barrier(只约束 z)
big = 1e3
floorCost = crocoddyl.CostModelResidual(
    state,
    crocoddyl.ActivationModelQuadraticBarrier(
        crocoddyl.ActivationBounds(np.array([-big, -big, Z_CLEAR]), np.array([big, big, big]))),
    crocoddyl.ResidualModelFrameTranslation(state, eid_r, np.zeros(3), nu))

uCost = crocoddyl.CostModelResidual(state, crocoddyl.ResidualModelControl(state, nu))

runCost = crocoddyl.CostModelSum(state, nu)
runCost.addCost("uReg", uCost, 1e-3)
runCost.addCost("jlim", stateBar, 300.0)
runCost.addCost("floor", floorCost, 50.0)
termCost = crocoddyl.CostModelSum(state, nu)
termCost.addCost("vel", velCost, 2.0)
termCost.addCost("relpos", posCost, 150.0)
termCost.addCost("jlim", stateBar, 300.0)

dt, N = 0.01, 80
runIAM = crocoddyl.IntegratedActionModelEuler(
    crocoddyl.DifferentialActionModelFreeFwdDynamics(state, actuation, runCost), dt)
runIAM.u_lb, runIAM.u_ub = -TAU, TAU
termIAM = crocoddyl.IntegratedActionModelEuler(
    crocoddyl.DifferentialActionModelFreeFwdDynamics(state, actuation, termCost), 0.0)

solver = crocoddyl.SolverBoxFDDP(crocoddyl.ShootingProblem(x0, [runIAM] * N, termIAM))
# 连续化: 速度目标逐步抬高, 每步热启动 → 推到力矩极限同时不掉进坏局部最优
xs, us = [x0] * (N + 1), [np.zeros(nu)] * N
direction = np.array([1.0, 0.0, 0.1])      # 大致平抛, 略上扬
for mag in [7., 8.5]:
    velRes.reference = pin.Motion(np.r_[direction * mag, np.zeros(3)])
    solver.solve(xs, us, 80)
    xs, us = list(solver.xs), list(solver.us)
    print(f"  目标mag={mag:4.1f} -> iters={solver.iter} cost={solver.cost:.3f}")

xs, us = np.array(solver.xs), np.array(solver.us)
qs, vs = xs[:, :NJ], xs[:, NJ:]
pin.forwardKinematics(rmodel, rdata, qs[-1], vs[-1]); pin.updateFramePlacements(rmodel, rdata)
vel = pin.getFrameVelocity(rmodel, rdata, eid_r, pin.LOCAL_WORLD_ALIGNED).linear
print(f"释放点={np.round(rdata.oMf[eid_r].translation,2)}  出手速度={np.round(vel,2)} "
      f"速率={np.linalg.norm(vel):.2f} m/s")
zmin = min(
    (pin.framesForwardKinematics(rmodel, rdata, q) or rdata.oMf[eid_r].translation[2]) for q in qs)
print(f"末端最低 z={zmin:.3f} (限≥{Z_CLEAR})  力矩峰值={np.round(np.abs(us).max(0),1)} (限{TAU})")
tpk = [np.argmax(np.abs(vs[:, j])) * dt for j in range(NJ)]
print(f"各关节角速度达峰时刻 J2,J3,J4={np.round(tpk,3)}s (近端→远端递增=鞭)")

out = PROJ / "models" / "whip_traj.npz"
np.savez(out, qs=qs, vs=vs, us=us, dt=dt, N=N,
         joint_names=np.array(["joint2", "join3", "joint4"]), q_start=q_start)
print(f"轨迹 -> {out}")