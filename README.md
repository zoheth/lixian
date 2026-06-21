# 离弦 · Lixian

> 箭在弦上,离弦即不可逆 —— 出手那一刻定胜负。

reBot Arm B601-DM **动态抛掷(tossing)** 研究项目。把网球抛进 1-2m 外的筐(TossingBot 类场景)。

名字取自「离弦之箭」:机械臂对球**欠驱动**——球一离手便只剩物理,控制权交还给重力,所以一切都压在释放的那一瞬。

## 关系

- 依赖上游控制库 **[reBotArm_control_py](../reBotArm_control_py)**(本地可编辑依赖):复用 IK、Pinocchio 动力学、真机控制、URDF 模型。
- 本项目只放**自己的研究代码**,保持上游 clone 干净、可独立更新。

## 仿真分层(最佳实践)

| 层 | 工具 | 用途 |
|---|---|---|
| 规划/分析 | Pinocchio + 解析弹道 | 廉价圈定可行域(扭矩/速度/射程) |
| 验证/训练 | **MuJoCo**(+ 后续 MJX) | 球为真实刚体、含抓放接触;物理验证 + RL |
| 可视化 | Viser / MeshCat | 仅渲染,**不是**物理 |

> 注意区分: 动力学库(Pinocchio)≠ 物理仿真器(MuJoCo)≠ 可视化器(Viser)。

## 路线

- [x] 阶段0 可行性(上游 example/sim/throw_planner.py): 配置限速下 ~1.7m, 扭矩约束
- [x] **步骤1 项目骨架**
- [x] 步骤2 URDF → MJCF(`models/rebot_arm.xml`, 力矩限±27/±7, 阻尼/电枢占位, 离屏渲染验证)
- [x] 步骤3 MuJoCo 场景: 臂 + 网球(weld) + 筐(`models/scene.xml`, 渲染验证)
- [x] 步骤5(甲) 管线烟雾测试: 球飞+落地+动画(`models/throw.gif`); 管线通, 未标定不准
      - 待修: ①PD超调释放速度 ②规划器LP多关节脆弱抵消→侧偏(应锁J1收紧到矢状面)
- [ ] 步骤4 真机标定(重力/摩擦, 修 J4 偏差)对齐仿真
- [ ] 步骤5b 规划器收紧到平面 + 精确释放 + 恢复真实扭矩限 → 可信投掷
- [ ] 步骤6 真机开环试扔 + J7 夹爪释放时机
- [ ] 步骤7 残差标定闭环 / RL(MJX @ 5070 Ti)

## 环境

```bash
uv sync
uv run python scripts/<...>.py
```

Python 3.10 · mujoco 3.9 · pinocchio 4.0
