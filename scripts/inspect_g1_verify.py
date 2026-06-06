#!/usr/bin/env python3
"""
G1 机器人 MuJoCo 可视化与配置校验脚本。

功能：
1. 加载 G1 MJCF 模型
2. 交叉校验 Actuator 分组、跟踪 Body 列表与 MJCF 模型的映射关系
3. 零重力 + 站立姿态，模拟"牵引绳悬挂"效果
4. 交互式 MuJoCo Viewer：[G]切换重力 [R]复位姿态 [0]打印关节角

用法: python scripts/inspect_g1_verify.py
依赖: pip install mujoco
"""

import os
import re
import sys
import mujoco
import mujoco.viewer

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

# Actuator 分组定义 (from g1.py G1_CYLINDER_CFG.actuators)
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

# 跟踪 Body 名称列表 (from flat_env_cfg.py G1FlatEnvCfg)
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


def verify_actuator_groups(model, joint_names):
    """校验 ACTUATOR_GROUPS 中的每个 regex 是否匹配到 MJCF 关节。

    joint_names: list of (joint_index, joint_name) tuples, excluding floating_base.
    返回: bool — 全部匹配为 True
    """
    print("\n" + "─" * 80)
    print("🔍 【Actuator 分组校验】")
    print(f"  共 {len(ACTUATOR_GROUPS)} 组执行器")
    total_matched = 0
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
                print(f"  ⚠️  分组 [{group_name}]: pattern '{pattern}' — 未匹配到任何关节!")
                all_ok = False
        total_matched += len(matched)
        status = "✅" if len(matched) == len(set(matched)) else "⚠️"
        print(f"  {status} {group_name:10s}: {len(matched):2d} 关节")
        if len(matched) <= 10:
            for m in matched:
                print(f"       - {m}")
        else:
            for m in matched[:5]:
                print(f"       - {m}")
            print(f"       ... 共 {len(matched)} 个")
    print(f"  总计: {total_matched} 个关节被覆盖")
    return all_ok


def verify_tracking_bodies(model):
    """校验 TRACKING_BODY_NAMES 中的每个 body 是否存在于 MJCF 模型。

    返回: (all_ok: bool, body_indices: list of int)
    """
    print("\n" + "─" * 80)
    print("🔍 【跟踪 Body 校验】")
    print(f"  共 {len(TRACKING_BODY_NAMES)} 个跟踪 Body")
    print(f"  锚点 Body: '{ANCHOR_BODY_NAME}'")
    all_ok = True
    body_indices = []

    model_body_set = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                      for i in range(model.nbody)}

    for body_name in TRACKING_BODY_NAMES:
        if body_name in model_body_set:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            body_indices.append(body_id)
            print(f"  ✅ {body_name:40s} (idx={body_id})")
        else:
            print(f"  ❌ {body_name:40s} — 未在模型中找到!")
            all_ok = False
            body_indices.append(-1)

    if ANCHOR_BODY_NAME in model_body_set:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ANCHOR_BODY_NAME)
        print(f"  ✅ anchor: {ANCHOR_BODY_NAME:36s} (idx={body_id})")
    else:
        print(f"  ❌ anchor: {ANCHOR_BODY_NAME:36s} — 未在模型中找到!")
        all_ok = False

    return all_ok, body_indices


def print_model_summary(model):
    """打印模型统计摘要"""
    print("\n" + "─" * 80)
    print("📊 【模型统计】")
    print(f"  总关节数:      {model.njnt} (含 1 个浮动基座)")
    print(f"  可驱动关节:    {model.njnt - 1} 个 hinge joint")
    print(f"  总刚体数:      {model.nbody} (含 1 个 world)")
    print(f"  总几何体数:    {model.ngeom}")
    print(f"  Site 数:       {model.nsite}")
    print(f"  Sensor 数:     {model.nsensor}")
    print(f"  位形维度 (nq): {model.nq}")
    print(f"  速度维度 (nv): {model.nv}")


def make_key_callback(model, data, qpos0, joint_names):
    """创建键盘回调闭包。

    闭包捕获 model, data, qpos0, joint_names 的引用。
    mujoco.viewer.launch_passive 的 key_callback 签名为 (int) -> None。
    """
    def key_callback(keycode):
        if keycode == ord("G"):  # G = toggle gravity
            if model.opt.gravity[2] == 0.0:
                model.opt.gravity = (0.0, 0.0, -9.81)
                print("🪨  重力: ON (正常重力 — 机器人将下落)")
            else:
                model.opt.gravity = (0.0, 0.0, 0.0)
                print("🎈 重力: OFF (牵引绳模式 — 机器人悬浮)")

        elif keycode == ord("R"):  # R = reset pose
            data.qpos[:] = qpos0
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            print("🔄 姿态已复位到初始站立姿态")

        elif keycode == ord("0"):  # 0 = print current joint angles
            print("\n📐 当前关节角度 (弧度):")
            for idx, jname in joint_names:
                qpos_index = 7 + (idx - 1)  # qpos[0:7] 是 free joint
                val = data.qpos[qpos_index]
                print(f"  {jname:40s} = {val:+.4f}")

    return key_callback


def main():
    print("=" * 80)
    print("  G1 机器人 MuJoCo 可视化与配置校验")
    print(f"  模型文件: {MJCF_PATH}")
    print("=" * 80)

    # ---------- 1. 加载模型 ----------
    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    data = mujoco.MjData(model)

    # ---------- 2. 收集关节名和刚体名 ----------
    # joint_names: list of (joint_index, joint_name), 排除 floating_base
    joint_names = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name and name != "floating_base_joint":
            joint_names.append((i, name))

    # ---------- 3. 计算初始站立 qpos ----------
    # qpos 布局: [free_joint(pos_x,pos_y,pos_z, quat_w,qx,qy,qz), hinge_0, hinge_1, ...]
    qpos0 = model.qpos0.copy()
    qpos0[0:3] = (0.0, 0.0, 0.79)          # 骨盆初始位置
    qpos0[3:7] = (1.0, 0.0, 0.0, 0.0)      # 单位四元数 = 无旋转

    # 根据 STANDING_POSE 的 regex 匹配设置每个关节角度
    applied_count = 0
    for i, jname in joint_names:
        for pattern, angle in STANDING_POSE.items():
            if re.match(pattern, jname):
                # hinge joint 在 qpos 中的索引: 跳过 free joint 的 7 个值
                qpos0[7 + (i - 1)] = angle
                applied_count += 1
                break

    data.qpos[:] = qpos0

    print(f"\n✅ 模型加载成功！")
    print(f"  已应用 {applied_count}/{len(joint_names)} 个关节的站立姿态")
    print(f"  未覆盖关节保持默认值 0.0")

    # ---------- 4. 零重力 = 牵引绳效果 ----------
    model.opt.gravity = (0.0, 0.0, 0.0)

    # ---------- 5. Forward 初始化运动学 ----------
    mujoco.mj_forward(model, data)

    # ---------- 6. 交叉校验 ----------
    groups_ok = verify_actuator_groups(model, joint_names)
    bodies_ok, body_indices = verify_tracking_bodies(model)
    print_model_summary(model)

    # 校验总结
    print("\n" + "─" * 80)
    if groups_ok and bodies_ok:
        print("🎉 校验结果: 全部通过!")
    else:
        print("⚠️  校验结果: 存在问题，请检查以上 ❌ 标记项!")
        if not groups_ok:
            print("   - Actuator 分组有不匹配的 pattern")
        if not bodies_ok:
            print("   - 跟踪 Body 列表有缺失的刚体名")

    # ---------- 7. 启动交互式 Viewer ----------
    print("\n" + "─" * 80)
    print("🖥️  启动 MuJoCo Viewer...")
    print("   操作说明:")
    print("     [G]   — 切换重力 (ON/OFF)")
    print("     [R]   — 复位到站立姿态")
    print("     [0]   — 打印当前所有关节角度")
    print("     [Esc] — 退出 Viewer")
    print("     🖱️   双击右侧关节名 → 弹出交互式滑块 (MuJoCo 内置)")
    print("     重力: OFF (模拟牵引绳悬挂)")
    print("─" * 80)

    # ---------- 7a. GL 环境预检 ----------
    gl_available = False
    try:
        _gl_ctx = mujoco.GLContext(100, 100)
        _gl_ctx.make_current()
        _gl_ctx.free()
        gl_available = True
    except Exception as e:
        print(f"\n⚠️  OpenGL 上下文初始化失败: {e}")
        print("   可能缺少 GPU 驱动或 EGL/GLX 库。跳过 Viewer 启动。")

    if not gl_available:
        print("   校验输出已完成。可在配置好图形驱动后重新运行以启动 Viewer。")
        print("─" * 80)
        return

    # ---------- 7b. 通过子进程启动 Viewer（隔离段错误）----------
    # viewer 使用 GLFW 创建窗口，若显示后端（GLX/EGL）不完整可能在 C 层
    # 触发 SIGSEGV，Python try/except 无法捕获。用子进程隔离，通过退出码判断。
    import subprocess
    viewer_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "_viewer_launcher.py",
    )
    with open(viewer_script, "w") as f:
        f.write(f'''#!/usr/bin/env python3
"""内部脚本 — 由 inspect_g1_verify.py 通过子进程调用以隔离 viewer 崩溃。"""
import mujoco
import mujoco.viewer
import re
import os

MJCF_PATH = {MJCF_PATH!r}
ACTUATOR_GROUPS = {ACTUATOR_GROUPS!r}
TRACKING_BODY_NAMES = {TRACKING_BODY_NAMES!r}
ANCHOR_BODY_NAME = {ANCHOR_BODY_NAME!r}
STANDING_POSE = {STANDING_POSE!r}


def make_key_callback(model, data, qpos0, joint_names):
    def key_callback(keycode):
        if keycode == ord("G"):
            if model.opt.gravity[2] == 0.0:
                model.opt.gravity = (0.0, 0.0, -9.81)
                print("🪨  重力: ON (正常重力 — 机器人将下落)")
            else:
                model.opt.gravity = (0.0, 0.0, 0.0)
                print("🎈 重力: OFF (牵引绳模式 — 机器人悬浮)")
        elif keycode == ord("R"):
            data.qpos[:] = qpos0
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            print("🔄 姿态已复位到初始站立姿态")
        elif keycode == ord("0"):
            print("\\n📐 当前关节角度 (弧度):")
            for idx, jname in joint_names:
                qpos_index = 7 + (idx - 1)
                val = data.qpos[qpos_index]
                print(f"  {{jname:40s}} = {{val:+.4f}}")
    return key_callback


model = mujoco.MjModel.from_xml_path(MJCF_PATH)
data = mujoco.MjData(model)

joint_names = []
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    if name and name != "floating_base_joint":
        joint_names.append((i, name))

qpos0 = model.qpos0.copy()
qpos0[0:3] = (0.0, 0.0, 0.79)
qpos0[3:7] = (1.0, 0.0, 0.0, 0.0)

for i, jname in joint_names:
    for pattern, angle in STANDING_POSE.items():
        if re.match(pattern, jname):
            qpos0[7 + (i - 1)] = angle
            break

data.qpos[:] = qpos0
model.opt.gravity = (0.0, 0.0, 0.0)
mujoco.mj_forward(model, data)

key_cb = make_key_callback(model, data, qpos0, joint_names)
mujoco.viewer.launch_passive(model, data, key_callback=key_cb)
''')
    try:
        result = subprocess.run(
            [sys.executable, viewer_script],
            timeout=600,
        )
        if result.returncode != 0:
            exit_signal = result.returncode
            if exit_signal < 0:
                signame = {11: "SIGSEGV", 6: "SIGABRT", 8: "SIGFPE"}.get(
                    abs(exit_signal), f"signal {abs(exit_signal)}"
                )
                print(f"\n⚠️  Viewer 进程异常终止 ({signame})，可能是图形驱动不完整。")
            else:
                print(f"\n⚠️  Viewer 进程退出码: {result.returncode}")
            print("   校验输出已完成。")
    except subprocess.TimeoutExpired:
        print("\n⚠️  Viewer 运行超时（正常退出用 Esc）。")
    finally:
        try:
            os.remove(viewer_script)
        except OSError:
            pass

    print("─" * 80)


if __name__ == "__main__":
    main()
