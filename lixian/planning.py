"""抛掷规划: 弹道 + 雅可比速度分配 + 扭矩可行性(网球)。

复用 Pinocchio(经 reBotArm_control_py)。投掷限定在矢状面(+x,+z)。
constant-accel 升速斜坡 q_wind --> q_rel(v: 0->qd_rel), 与扭矩可行性自洽。
"""
import numpy as np
import pinocchio as pin
from scipy.optimize import linprog

from reBotArm_control_py.dynamics import load_dynamics_model

G = 9.81
BALL = 0.057
TAU_MAX = np.array([27., 27., 27., 7., 7., 7.])
VLIM0 = np.array([5., 5., 5., 3., 3., 3.])

_model = load_dynamics_model()
_eid = _model.getFrameId("end_link")
_fr = _model.frames[_eid]
_model.appendBodyToJoint(_fr.parentJoint, pin.Inertia(BALL, np.zeros(3), np.zeros((3, 3))), _fr.placement)
_data = _model.createData()
NV = _model.nv
_lo = np.array([x if np.isfinite(x) else -np.pi for x in _model.lowerPositionLimit])
_hi = np.array([x if np.isfinite(x) else np.pi for x in _model.upperPositionLimit])


def fk_jac(q):
    pin.forwardKinematics(_model, _data, q)
    pin.updateFramePlacements(_model, _data)
    pin.computeJointJacobians(_model, _data, q)
    return _data.oMf[_eid].translation.copy(), pin.getFrameJacobian(_model, _data, _eid, pin.LOCAL_WORLD_ALIGNED)[:3, :]


def max_speed_in_dir(Jv, d, vlim):
    c = np.r_[np.zeros(NV), -1.0]
    A_eq = np.c_[Jv, -d.reshape(3, 1)]
    bounds = [(-vlim[i], vlim[i]) for i in range(NV)] + [(0, None)]
    sol = linprog(c, A_eq=A_eq, b_eq=np.zeros(3), bounds=bounds)
    return (sol.x[-1], sol.x[:NV]) if sol.success else (0.0, np.zeros(NV))


def ball_range(pz, v):
    vh = np.hypot(v[0], v[1]); vz = v[2]
    disc = vz * vz + 2 * G * pz
    return 0.0 if disc < 0 else vh * (vz + np.sqrt(disc)) / G


def torque_ok(q_rel, qd_rel, vlim):
    """constant-accel 斜坡, 返回 (最小扭矩占用比, 对应 T, q_wind)。不可行->inf。"""
    best = (np.inf, None, None)
    for T in np.linspace(0.2, 1.2, 16):
        q_wind = q_rel - 0.5 * qd_rel * T
        if np.any(q_wind < _lo - 1e-6) or np.any(q_wind > _hi + 1e-6):
            continue
        qdd = qd_rel / T
        peak = np.zeros(NV)
        for frac in np.linspace(0, 1, 25):
            q = q_wind + 0.5 * qd_rel * T * frac**2
            peak = np.maximum(peak, np.abs(pin.rnea(_model, _data, q, qd_rel * frac, qdd)))
        ratio = np.max(peak / TAU_MAX)
        if ratio < best[0]:
            best = (ratio, T, q_wind)
    return best


def plan_throw(bin_x=1.2, vlim_scale=1.0):
    """选一个'落点世界x 最接近 bin_x'的可行投掷。返回轨迹参数 dict 或 None。"""
    vlim = VLIM0 * vlim_scale
    poses = [np.array([0., j2, j3, 0., j5, 0.])
             for j2 in np.linspace(-2.6, -0.3, 8)
             for j3 in np.linspace(-2.6, -0.3, 9)
             for j5 in np.linspace(-1.0, 1.0, 3)]
    best = None
    for q_rel in poses:
        p_rel, Jv = fk_jac(q_rel)
        for th in np.radians(np.linspace(15, 80, 12)):
            d = np.array([np.cos(th), 0.0, np.sin(th)])
            s, qd = max_speed_in_dir(Jv, d, vlim)
            if s <= 1e-3:
                continue
            ratio, T, q_wind = torque_ok(q_rel, qd, vlim)
            if ratio > 1.0:
                continue
            R = ball_range(p_rel[2], s * d)
            land_x = p_rel[0] + R
            err = abs(land_x - bin_x)
            if best is None or err < best["err"]:
                best = dict(err=err, q_rel=q_rel, qd_rel=qd, q_wind=q_wind, T=T,
                            launch_deg=np.degrees(th), speed=s, R=R,
                            release_pos=p_rel, land_x=land_x, ratio=ratio,
                            v_rel=s * d)
    return best


def ramp_traj(q_wind, qd_rel, T, t):
    """constant-accel 斜坡在时刻 t 的 (q, qd, qdd)。t<=T。"""
    qdd = qd_rel / T
    tc = np.clip(t, 0, T)
    return q_wind + 0.5 * qdd * tc**2, qdd * tc, qdd