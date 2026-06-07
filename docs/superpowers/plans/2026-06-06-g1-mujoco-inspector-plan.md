# G1 MuJoCo Inspector 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 创建两个独立 MuJoCo 脚本，用于加载 G1 机器人模型、打印模型信息、交叉校验与 Python 配置的映射关系，并通过零重力模拟牵引绳悬挂效果进行交互式可视化。

**Architecture:** 两个独立 Python 脚本，仅依赖 `mujoco` 包，不依赖 Isaac Lab/Isaac Sim。`inspect_g1_model.py` 负责信息输出，`inspect_g1_verify.py` 负责校验 + 交互式 Viewer。配置常量从 Python 源码中硬编码提取。

**Tech Stack:** Python 3.8+, mujoco 3.x

---

## 文件结构

| 文件 | 类型 | 职责 |
|---|---|---|
| `scripts/inspect_g1_model.py` | 新建 | 加载 MJCF，打印关节/刚体/几何体/Site/Sensor 全量信息 |
| `scripts/inspect_g1_verify.py` | 新建 | 配置硬编码 + 交叉校验 + 零重力 Viewer + 键盘交互 |

MJCF 路径：`source/whole_body_tracking/whole_body_tracking/assets/unitree_description/mjcf/g1.xml`
Mesh 路径：相对于 XML 的 `../meshes/g1/`，MuJoCo 自动解析。

---

### Task 1: 轻量模型信息打印脚本 `inspect_g1_model.py`

**Files:**
- Create: `scripts/inspect_g1_model.py`

- [ ] **Step 1: 创建脚本骨架，加载模型**

```python
#!/usr/bin/env python3
"""
G1 机器人 MuJoCo 模型信息打印脚本。
加载 MJCF 模型文件，打印所有关节、刚体、几何体、Site 和 Sensor 的详细信息。
不依赖 Isaac Lab/Isaac Sim，仅需 `pip install mujoco`。

用法: python scripts/inspect_g1_model.py
"""

import os
import sys
import mujoco

# 计算项目根目录和 MJCF 文件路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MJCF_PATH = os.path.join(
    PROJECT_ROOT,
    "source/whole_body_tracking/whole_body_tracking/assets/unitree_description/mjcf/g1.xml",
)


def main():
    print("=" * 80)
    print("  G1 机器人 MuJoCo 模型信息")
    print(f"  模型文件: {MJCF_PATH}")
    print("=" * 80)

    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    data = mujoco.MjData(model)
    print(f"\n✅ 模型加载成功！")
    print(f"  - 关节总数 (njnt): {model.njnt}")
    print(f"  - 自由度数 (nq):   {model.nq}")
    print(f"  - 速度维度 (nv):   {model.nv}")
    print(f"  - 刚体总数 (nbody): {model.nbody}")
    print(f"  - 执行器数 (nu):    {model.nu}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证骨架可运行**

```bash
cd /home/ljp/human_learn/whole_body_tracking && python scripts/inspect_g1_model.py
```
预期输出：打印模型统计信息，无报错。

- [ ] **Step 3: 添加关节列表打印函数**

在 `main()` 中添加：
```python
def print_joints(model):
    """打印所有关节的名称、类型、限位范围、所属刚体"""
    joint_type_names = {
        mujoco.mjtJoint.mjJNT_FREE: "free",
        mujoco.mjtJoint.mjJNT_BALL: "ball",
        mujoco.mjtJoint.mjJNT_SLIDE: "slide",
        mujoco.mjtJoint.mjJNT_HINGE: "hinge",
    }
    print("\n" + "─" * 80)
    print("【关节列表】")
    print(f"  {'idx':<4s} {'name':<40s} {'type':<8s} {'range':<24s} {'body'}")
    print(f"  {'---':<4s} {'----':<40s} {'----':<8s} {'-----':<24s} {'----'}")
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name is None:
            continue
        jnt_type = joint_type_names.get(model.jnt_type[i], f"unk({model.jnt_type[i]})")
        if model.jnt_limited[i]:
            r = model.jnt_range[i]
            range_str = f"[{r[0]:.4f}, {r[1]:.4f}]"
        else:
            range_str = "[-inf, inf]"
        body_id = model.jnt_bodyid[i]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "world"
        print(f"  {i:<4d} {name:<40s} {jnt_type:<8s} {range_str:<24s} {body_name}")
```

这部分代码使用 `mujoco.mj_id2name` 查找名称，`jnt_type` 判断关节类型（free/hinge/slide/ball），`jnt_limited` + `jnt_range` 获取限位。`jnt_bodyid` 查找关节所属的刚体。

- [ ] **Step 4: 添加刚体列表打印函数**

```python
def print_bodies(model):
    """打印所有刚体的名称、父刚体、索引"""
    print("\n" + "─" * 80)
    print("【刚体列表】")
    print(f"  {'idx':<4s} {'name':<40s} {'parent':<20s} {'root?'}")
    print(f"  {'---':<4s} {'----':<40s} {'------':<20s} {'-----'}")
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "world"
        parent_id = model.body_parentid[i]
        parent_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id) or "world"
        root_marker = "*" if model.body_rootid[i] == i else ""
        print(f"  {i:<4d} {name:<40s} {parent_name:<20s} {root_marker}")
```

`body_parentid` 提供刚体树结构的父子关系，`body_rootid` 标识根刚体。

- [ ] **Step 5: 添加 Site 和 Sensor 列表打印**

```python
def print_sites(model):
    """打印所有 site 的名称、位置和所属刚体"""
    print("\n" + "─" * 80)
    print("【Site 列表】")
    print(f"  {'idx':<4s} {'name':<30s} {'on body':<30s}")
    print(f"  {'---':<4s} {'----':<30s} {'-------':<30s}")
    for i in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i)
        body_id = model.site_bodyid[i]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "world"
        print(f"  {i:<4d} {name:<30s} {body_name:<30s}")


def print_sensors(model):
    """打印所有 sensor 信息"""
    print("\n" + "─" * 80)
    print("【Sensor 列表】")
    sensor_types = {
        mujoco.mjtSensor.mjSENS_FRAMEPOS: "framepos",
    }
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        obj_id = model.sensor_objid[i]
        obj_type = model.sensor_objtype[i]
        obj_name = "?"
        if obj_type == mujoco.mjtObj.mjOBJ_SITE:
            obj_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, obj_id)
        elif obj_type == mujoco.mjtObj.mjOBJ_BODY:
            obj_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, obj_id)
        print(f"  {i:2d}: {name:<30s} attached to [{obj_name}]")
```

- [ ] **Step 6: 添加几何体列表打印**

```python
def print_geoms(model):
    """打印所有几何体的名称、类型和所属刚体"""
    geom_types = {
        mujoco.mjtGeom.mjGEOM_PLANE: "plane",
        mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
        mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
        mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
        mujoco.mjtGeom.mjGEOM_MESH: "mesh",
        mujoco.mjtGeom.mjGEOM_BOX: "box",
    }
    print("\n" + "─" * 80)
    print("【几何体列表】(共 {} 个)".format(model.ngeom))
    print(f"  {'idx':<4s} {'name':<30s} {'type':<10s} {'body':<25s} {'group'}")
    print(f"  {'---':<4s} {'----':<30s} {'----':<10s} {'----':<25s} {'-----'}")
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "(unnamed)"
        geom_type = geom_types.get(model.geom_type[i], f"unk({model.geom_type[i]})")
        body_id = model.geom_bodyid[i]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "world"
        group = model.geom_group[i]
        print(f"  {i:<4d} {name:<30s} {geom_type:<10s} {body_name:<25s} {group}")
```

- [ ] **Step 7: 整合所有函数并运行验证**

修改 `main()` 依次调用所有打印函数。运行验证：

```bash
cd /home/ljp/human_learn/whole_body_tracking && python scripts/inspect_g1_model.py
```

预期输出：完整的模型信息，包括 30 个关节、31 个刚体、所有几何体、8 个 site、5 个 sensor。

---

### Task 2: 完整校验与可视化脚本 `inspect_g1_verify.py` — 配置常量与模型加载

**Files:**
- Create: `scripts/inspect_g1_verify.py`

- [ ] **Step 1: 创建脚本骨架，硬编码配置常量**

```python
#!/usr/bin/env python3
"""
G1 机器人 MuJoCo 可视化与配置校验脚本。

功能：
1. 加载 G1 MJCF 模型
2. 交叉校验 Actuator 分组、跟踪 Body 列表与 MJCF 模型的映射
3. 零重力 + 站立姿态，模拟"牵引绳悬挂"
4. 交互式 MuJoCo Viewer：[G]切换重力 [R]复位姿态 [0]打印关节角

用法: python scripts/inspect_g1_verify.py
依赖: pip install mujoco
"""

import os
import re
import sys
import mujoco
import mujoco.viewer
import numpy as np

# =============================================================================
# 硬编码配置常量（提取自 g1.py, flat_env_cfg.py）
# 迁移到其他机器人时，修改这里的配置即可重新校验。
# =============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MJCF_PATH = os.path.join(
    PROJECT_ROOT,
    "source/whole_body_tracking/whole_body_tracking/assets/unitree_description/mjcf/g1.xml",
)

# Actuator 分组定义 (from g1.py)
# key: 分组名, value: joint_names_expr 正则列表
ACTUATOR_GROUPS = {
    "legs": [
        ".*_hip_yaw_joint",
        ".*_hip_roll_joint",
        ".*_hip_pitch_joint",
        ".*_knee_joint",
    ],
    "feet": [
        ".*_ankle_pitch_joint",
        ".*_ankle_roll_joint",
    ],
    "waist": [
        "waist_roll_joint",
        "waist_pitch_joint",
    ],
    "waist_yaw": [
        "waist_yaw_joint",
    ],
    "arms": [
        ".*_shoulder_pitch_joint",
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_elbow_joint",
        ".*_wrist_roll_joint",
        ".*_wrist_pitch_joint",
        ".*_wrist_yaw_joint",
    ],
}

# 跟踪 Body 名称列表 (from flat_env_cfg.py)
TRACKING_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

# 锚点 Body 名称 (from flat_env_cfg.py)
ANCHOR_BODY_NAME = "torso_link"

# 初始站立关节角度 (from g1.py G1_CYLINDER_CFG.init_state.joint_pos)
# 格式: {regex_pattern: target_angle_in_radians}
STANDING_POSE = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


def main():
    print("=" * 80)
    print("  G1 机器人 MuJoCo 可视化与配置校验")
    print(f"  模型文件: {MJCF_PATH}")
    print("=" * 80)
    # 后续步骤在此添加


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证骨架可运行**

```bash
cd /home/ljp/human_learn/whole_body_tracking && python scripts/inspect_g1_verify.py
```

- [ ] **Step 3: 添加模型加载与站立姿态初始化**

在 `main()` 中添加模型加载和站立姿态计算逻辑：

```python
    # ---------- 1. 加载模型 ----------
    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    data = mujoco.MjData(model)

    # ---------- 2. 收集模型中的关节名列表 ----------
    joint_names = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name and name != "floating_base_joint":
            joint_names.append((i, name))
    body_names_list = []
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name and name != "world":
            body_names_list.append(name)

    # ---------- 3. 计算初始站立 qpos ----------
    # qpos 布局: [free_joint(pos_x,pos_y,pos_z, quat_w,x,y,z), joint_0, joint_1, ...]
    qpos0 = model.qpos0.copy()
    # 设置 pelvis 位置
    qpos0[0:3] = (0.0, 0.0, 0.79)  # 骨盆初始高度
    qpos0[3:7] = (1.0, 0.0, 0.0, 0.0)  # 单位四元数 = 无旋转

    # 根据 STANDING_POSE 的 regex 匹配设置关节角度
    for i, jname in joint_names:
        for pattern, angle in STANDING_POSE.items():
            if re.match(pattern, jname):
                qpos0[7 + (i - 1)] = angle
                break

    data.qpos[:] = qpos0

    # ---------- 4. 零重力 = 牵引绳效果 ----------
    model.opt.gravity = (0.0, 0.0, 0.0)

    # ---------- 5. Forward 初始化运动学 ----------
    mujoco.mj_forward(model, data)

    print(f"\n✅ 模型加载成功！")
    print(f"  关节总数: {model.njnt} (含 1 个浮动基座)")
    print(f"  刚体总数: {model.nbody}")
    print(f"  初始姿态已应用，重力: OFF (模拟牵引绳)")
```

**逻辑说明：**

`qpos` 的布局由 MuJoCo 按关节定义顺序自动排列。第 0 个关节是 `floating_base_joint`（free joint），占据 qpos 的前 7 个分量（位置 3 + 四元数 4）。后面的 hinge joint 各占 1 个分量，从 `qpos[7]` 开始。`joint_names` 枚举时跳过了 `i=0`（floating_base），所以 hinge joint 在 `qpos` 中的索引为 `7 + (i - 1)`。

`STANDING_POSE` 使用正则匹配关节名，这样 `.*_hip_pitch_joint` 可以同时匹配 `left_hip_pitch_joint` 和 `right_hip_pitch_joint`，与 `g1.py` 中的 init_state 逻辑一致。

零重力 `gravity=(0,0,0)` 使机器人悬浮在初始姿态不变，等价于用牵引绳吊着骨盆。用户可以拖动被动关节滑块查看各关节运动范围，机器人不会因重力下落。

- [ ] **Step 4: 验证模型加载与姿态初始化**

```bash
cd /home/ljp/human_learn/whole_body_tracking && python3 -c "
import os, re, sys
sys.path.insert(0, 'scripts')
# Quick test of standing pose logic
import mujoco
MJCF_PATH = 'source/whole_body_tracking/whole_body_tracking/assets/unitree_description/mjcf/g1.xml'
model = mujoco.MjModel.from_xml_path(MJCF_PATH)
data = mujoco.MjData(model)

STANDING_POSE = {
    '.*_hip_pitch_joint': -0.312,
    '.*_knee_joint': 0.669,
    '.*_ankle_pitch_joint': -0.363,
    '.*_elbow_joint': 0.6,
    'left_shoulder_roll_joint': 0.2,
    'left_shoulder_pitch_joint': 0.2,
    'right_shoulder_roll_joint': -0.2,
    'right_shoulder_pitch_joint': 0.2,
}

joint_names = []
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    if name and name != 'floating_base_joint':
        joint_names.append((i, name))

qpos0 = model.qpos0.copy()
qpos0[0:3] = (0.0, 0.0, 0.79)
qpos0[3:7] = (1.0, 0.0, 0.0, 0.0)

applied = {}
for i, jname in joint_names:
    for pattern, angle in STANDING_POSE.items():
        if re.match(pattern, jname):
            qpos0[7 + (i - 1)] = angle
            applied[jname] = angle
            break

print('Applied poses:', len(applied))
for name, angle in applied.items():
    print(f'  {name}: {angle}')
# Check that all expected had a match
# 29 hinge joints, 8 patterns should cover them
# legs: 8 (hip_pitch*2 + hip_roll*2 + hip_yaw*2 + knee*2)
# feet: 4 ankle joints
# waist: 2
# waist_yaw: 1
# arms: 14 (shoulder_pitch*2 + shoulder_roll*2 + shoulder_yaw*2 + elbow*2 + wrist_roll*2 + wrist_pitch*2 + wrist_yaw*2)
# Total that should match: 8+4+2+1+14 = 29 ✓
# But STANDING_POSE only has 8 patterns, some joints don't have a match
# These will stay at qpos0 values (0.0) which is fine
unmatched = [name for i, name in joint_names if name not in applied]
print(f'Unmatched (use default 0.0): {len(unmatched)}')
for name in unmatched:
    print(f'  {name}')
"
```
预期输出：Applied poses = 8 patterns × matched joints，Unmatched joints 保持默认值 0.0。

---

### Task 3: 交叉校验逻辑

**Files:**
- Modify: `scripts/inspect_g1_verify.py` — 在 `main()` 中添加校验函数

- [ ] **Step 1: 添加 Actuator 分组校验函数**

在脚本中添加：
```python
def verify_actuator_groups(model, joint_names):
    """校验 ACTUATOR_GROUPS 中的每个 regex 是否匹配到 MJCF 关节"""
    print("\n" + "─" * 80)
    print("🔍 【Actuator 分组校验】")
    print(f"  共 {len(ACTUATOR_GROUPS)} 组执行器")
    all_ok = True
    for group_name, patterns in ACTUATOR_GROUPS.items():
        matched = []
        for pattern in patterns:
            group_matches = []
            for idx, jname in joint_names:
                if re.match(pattern, jname):
                    group_matches.append(jname)
            if group_matches:
                matched.extend(group_matches)
            else:
                print(f"  ⚠️  分组 [{group_name}]: pattern '{pattern}' 未匹配到任何关节!")
                all_ok = False
        status = "✅" if matched else "❌"
        print(f"  {status} {group_name:10s}: {len(matched):2d} 关节 — {matched}")
    return all_ok
```

**逻辑说明：**

遍历 `ACTUATOR_GROUPS` 的每个分组，对每个 `joint_names_expr`（正则表达式）在模型关节名列表中逐个匹配。`re.match` 对 `".*_hip_yaw_joint"` 可以同时匹配 `left_hip_yaw_joint` 和 `right_hip_yaw_joint`。如果某个 pattern 匹配不到任何关节，发出告警——这意味着迁移时关节命名不一致。

- [ ] **Step 2: 添加跟踪 Body 校验函数**

```python
def verify_tracking_bodies(model):
    """校验 TRACKING_BODY_NAMES 中的每个 body 是否存在于 MJCF 模型"""
    print("\n" + "─" * 80)
    print("🔍 【跟踪 Body 校验】")
    print(f"  共 {len(TRACKING_BODY_NAMES)} 个跟踪 Body")
    print(f"  锚点 Body: '{ANCHOR_BODY_NAME}'")
    all_ok = True

    model_body_set = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                      for i in range(model.nbody)}

    for body_name in TRACKING_BODY_NAMES:
        if body_name in model_body_set:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            print(f"  ✅ {body_name:40s} (idx={body_id})")
        else:
            print(f"  ❌ {body_name:40s} — 未在模型中找到!")
            all_ok = False

    if ANCHOR_BODY_NAME in model_body_set:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ANCHOR_BODY_NAME)
        print(f"  ✅ anchor: {ANCHOR_BODY_NAME:36s} (idx={body_id})")
    else:
        print(f"  ❌ anchor: {ANCHOR_BODY_NAME:36s} — 未在模型中找到!")
        all_ok = False

    return all_ok
```

**逻辑说明：**

`TRACKING_BODY_NAMES` 定义了 14 个需要跟踪的刚体（骨盆、髋、膝、踝、躯干、肩、肘、手腕）。`MotionLoader` 在加载 `motion.npz` 时按 `body_indexes` 过滤 `body_pos_w` 等数据，索引顺序必须与 `TRACKING_BODY_NAMES` 在模型中的顺序一致。`robot.find_bodies(body_names, preserve_order=True)` 返回的索引被用作 `body_indexes`。校验步骤确认每个名称都存在于模型中，以及锚点 `torso_link` 也存在。

- [ ] **Step 3: 添加模型统计摘要**

```python
def print_model_summary(model, joint_names):
    """打印模型统计摘要"""
    print("\n" + "─" * 80)
    print("📊 【模型统计】")
    print(f"  总关节数:    {model.njnt} (含 1 个浮动基座)")
    print(f"  可驱动关节:  {model.njnt - 1} 个 hinge joint")
    print(f"  总刚体数:    {model.nbody} (含 1 个 world)")
    print(f"  总几何体数:  {model.ngeom}")
    print(f"  Site 数:     {model.nsite}")
    print(f"  Sensor 数:   {model.nsensor}")
    print(f"  DOF (nq):    {model.nq}")
    print(f"  Vel (nv):    {model.nv}")
```

- [ ] **Step 4: 集成校验到 main()，运行验证**

在 `main()` 中调用：
```python
    verify_actuator_groups(model, joint_names)
    verify_tracking_bodies(model)
    print_model_summary(model, joint_names)
```

运行验证：
```bash
cd /home/ljp/human_learn/whole_body_tracking && python scripts/inspect_g1_verify.py
```

预期输出：所有 Actuator 分组、跟踪 Body 全部匹配。

---

### Task 4: 交互式 MuJoCo Viewer

**Files:**
- Modify: `scripts/inspect_g1_verify.py` — 在 `main()` 末尾添加 Viewer 启动

- [ ] **Step 1: 添加键盘回调函数**

在脚本中添加：
```python
def make_key_callback(model, data, qpos0, joint_names):
    """创建键盘回调闭包，捕获 model, data, qpos0。

    闭包设计原因：mujoco.viewer.launch_passive 的 key_callback 只接受
    一个 keycode(int) 参数，无法传递额外数据。用闭包捕获所需的引用。
    """
    def key_callback(keycode):
        if keycode == ord("G"):  # G = toggle gravity
            if model.opt.gravity[2] == 0.0:
                model.opt.gravity = (0.0, 0.0, -9.81)
                print("🪨  重力: ON (正常重力)")
            else:
                model.opt.gravity = (0.0, 0.0, 0.0)
                print("🎈 重力: OFF (牵引绳模式)")

        elif keycode == ord("R"):  # R = reset pose
            data.qpos[:] = qpos0
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            print("🔄 姿态已复位到站立姿态")

        elif keycode == ord("0"):  # 0 = print current joint angles
            print("\n当前关节角度 (弧度):")
            for idx, jname in joint_names:
                qpos_index = 7 + (idx - 1)  # qpos[0:7] 是 free joint
                val = data.qpos[qpos_index]
                print(f"  {jname:40s} = {val:+.4f}")

    return key_callback
```

**逻辑说明：**

`key_callback(int) -> None` 是 MuJoCo 3.x viewer 的标准键盘回调接口。闭包捕获 `model`, `data`, `qpos0`, `joint_names` 的引用。

- **G 键**：切换重力。`gravity[2]` 是 z 分量，设为 0 是悬浮模式，设为 -9.81 是正常重力。这在迁移时很有用——你想看机器人站立姿态时关掉重力，想验证物理时打开重力。
- **R 键**：将所有关节恢复到 `qpos0`（站立姿态），速度清零。等价于把机器人"拉回原位"。
- **0 键**：打印当前所有关节角度。关节在 qpos 中的索引 = `7 + (joint_index - 1)`，因为 qpos[0:7] 被 free joint 占据。

- [ ] **Step 2: 添加 Viewer 启动代码**

在 `main()` 末尾添加：
```python
    # ---------- 6. 启动交互式 Viewer ----------
    print("\n" + "─" * 80)
    print("🖥️  启动 MuJoCo Viewer...")
    print("   操作说明:")
    print("     [G] — 切换重力 (ON/OFF)")
    print("     [R] — 复位到站立姿态")
    print("     [0] — 打印当前所有关节角度")
    print("     [Esc] — 退出")
    print("     🖱️  双击关节名 → 弹出滑块 (MuJoCo 内置功能)")
    print("     重力: OFF (模拟牵引绳悬挂)")
    print("─" * 80)

    key_cb = make_key_callback(model, data, qpos0, joint_names)
    mujoco.viewer.launch_passive(model, data, key_callback=key_cb)
```

使用 `launch_passive` 而非 `launch`，因为 passive viewer 允许用户在 UI 中双击关节名弹出交互式滑块。`show_left_ui=True`（默认）显示关节列表，`show_right_ui=True`（默认）显示关节滑块面板。

- [ ] **Step 3: 运行完整脚本验证**

```bash
cd /home/ljp/human_learn/whole_body_tracking && python scripts/inspect_g1_verify.py
```

预期：
- 校验输出全部 ✅
- Viewer 窗口弹出，机器人呈站立姿态悬浮
- 右侧面板显示关节列表，可双击关节弹出滑块拖拽
- 按 G 机器人开始下落（重力开启），再按 G 恢复悬浮
- 按 R 机器人回到站立姿态
- 按 0 终端打印当前所有关节角度
- 按 Esc 退出

---

## 自审检查

1. **Spec 覆盖**: 
   - 轻量信息打印 → Task 1 (Step 3-7)
   - 完整校验 + 可视化 → Task 2-4
   - 零重力牵引绳 → Task 2 Step 3, Task 4 Step 1
   - Actuator 分组校验 → Task 3 Step 1
   - 跟踪 Body 校验 → Task 3 Step 2
   - 键盘回调 → Task 4 Step 1

2. **无占位符**: 所有步骤含完整代码。

3. **类型一致性**: `joint_names` 格式统一为 `list of (joint_index, joint_name)`，qpos 索引公式 `7 + (idx - 1)` 保持一致。
