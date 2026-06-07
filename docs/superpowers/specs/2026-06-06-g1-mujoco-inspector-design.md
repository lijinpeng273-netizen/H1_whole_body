# G1 机器人 MuJoCo 可视化与配置校验脚本

## 目标

为 whole_body_tracking 项目生成两个独立脚本，用于在 MuJoCo 中查看 G1 机器人模型结构，并交叉校验关节/刚体与 Python 配置（执行器分组、观测 body 列表）的映射关系。服务于将项目迁移到其他机器人时的关节修改验证。

## 不依赖 Isaac Lab/Isaac Sim，仅需 `pip install mujoco`。

## 文件清单

| 文件 | 用途 | 行数 |
|---|---|---|
| `scripts/inspect_g1_model.py` | 轻量信息打印：加载 MJCF，打印所有关节/刚体/执行器名和索引 | ~80 |
| `scripts/inspect_g1_verify.py` | 完整校验 + 交互式可视化：交叉校验配置映射，启动 Viewer 交互检查 | ~300 |

## 设计决策

- **零重力模拟牵引绳**：`model.opt.gravity = (0, 0, 0)` 使机器人悬浮在初始站立姿态，等价于 harness/tether 效果，无需修改原始 MJCF。
- **配置硬编码**：将 `g1.py` 中的 Actuator 分组和 `flat_env_cfg.py` 中的 body_names/anchor_body 硬编码进脚本，避免 import Isaac Lab。
- **静态校验先行**：启动 Viewer 前完成所有校验并报告结果，用户一目了然。

## inspect_g1_model.py 设计

1. 使用 `ASSET_DIR` 定位 `mjcf/g1.xml`
2. `mujoco.MjModel.from_xml_path()` 加载
3. 打印关节表（name, type, range）、刚体表、执行器表
4. 打印 site 列表和 sensor 列表
5. 统计摘要（总关节数、自由度数等）

## inspect_g1_verify.py 设计

### 1. 配置常量

硬编码以下配置字典：
- `ACTUATOR_GROUPS`: 5 组执行器，每组的 `joint_names_expr` 列表
- `TRACKING_BODY_NAMES`: 14 个跟踪 body
- `ANCHOR_BODY_NAME`: `"torso_link"`
- `STANDING_POSE`: 站立关节角度（与 `g1.py` init_state 一致）

### 2. 加载与初始化

- 加载 MJCF
- 根据 `STANDING_POSE` 的 regex 匹配设置 `qpos0` 和初始 `data.qpos`
- 设置 `gravity = (0, 0, 0)`
- 调用 `mj_forward` 初始化运动学

### 3. 交叉校验

- **执行器分组校验**：对每组执行器的 regex pattern，在模型关节名中匹配，统计命中数，报告未命中 pattern。
- **跟踪 Body 校验**：逐一检查 `TRACKING_BODY_NAMES` 是否在模型 body_names 中。
- **锚点 Body 校验**：检查 `ANCHOR_BODY_NAME` 是否存在。

### 4. 交互式 Viewer

使用 `mujoco.viewer.launch` 启动，注册键盘回调：
- `G` — 切换重力开关
- `R` — 复位到站立姿态
- `0` — 打印当前所有关节角度
- `Esc` — 退出
- 依赖 MuJoCo viewer 内置的 passive joint 滑块进行关节拖拽

## 验证方式

- 在项目根目录运行 `python scripts/inspect_g1_model.py`，确认输出完整无报错
- 运行 `python scripts/inspect_g1_verify.py`，确认：
  - 校验结果全部通过
  - Viewer 正常启动，机器人呈站立姿态悬浮
  - 可拖拽关节滑块，关节运动正常
  - 键盘回调正常工作
