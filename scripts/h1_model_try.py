#!/usr/bin/env python3
"""
H1 机器人 MuJoCo 模型信息打印 + 可视化脚本。
加载 MJCF 模型文件，打印所有关节、刚体、几何体、Site 和 Sensor 的详细信息，
然后启动交互式 MuJoCo Viewer 持续显示机器人状态。
不依赖 Isaac Lab/Isaac Sim，仅需 `pip install mujoco`。

用法: python scripts/h1_model_try.py
Viewer 快捷键:
  [4] 切换重力  [5] 复位站立姿态  [6] 打印关节角度  [Esc] 退出
"""

import os
import re
import sys
import mujoco
import mujoco.viewer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MJCF_PATH = os.path.join(
    PROJECT_ROOT,
    "source/whole_body_tracking/whole_body_tracking/assets/unitree_description/mjcf/h1sum.xml",
)
# H1 初始站立关节角度 (来自 MJCF keyframe home 位置)
# key: 正则匹配模式, value: 弧度值
STANDING_POSE = {
    ".*_hip_pitch_joint": -0.4,
    ".*_knee_joint": 0.8,
    ".*_ankle_joint": -0.4,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}

def _make_key_callback(model, data, qpos0, joint_names):
    """创建键盘回调闭包：4=重力, 5=复位, 6=打印关节角"""
    def key_callback(keycode):
        if keycode == ord("4"):
            if model.opt.gravity[2] == 0.0:
                model.opt.gravity = (0.0, 0.0, -9.81)
                print("🪨  重力: ON (正常重力)")
            else:
                model.opt.gravity = (0.0, 0.0, 0.0)
                print("🎈 重力: OFF (牵引绳模式)")

        elif keycode == ord("5"):
            data.qpos[:] = qpos0
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            print("🔄 姿态已复位到站立姿态")

        elif keycode == ord("6"):
            print("\n📐 当前关节角度 (弧度):")
            for idx, jname in joint_names:
                qpos_index = 7 + (idx - 1)
                val = data.qpos[qpos_index]
                print(f"  {jname:40s} = {val:+.4f}")

    return key_callback

def main():
    print("=" * 80)
    print("  H1 机器人 MuJoCo 模型信息 + 可视化")
    print(f"  模型文件: {MJCF_PATH}")
    print("=" * 80)

    # 加载模型
    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    data = mujoco.MjData(model)

    # --- 收集关节信息 ---
    joint_names = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name and name != "floating_base_joint":
            joint_names.append((i, name))

    # --- 设置站立姿态 ---
    qpos0 = model.qpos0.copy()
    qpos0[0:3] = (0.0, 0.0, 0.98)          # H1 骨盆高度 ~0.98m
    qpos0[3:7] = (1.0, 0.0, 0.0, 0.0)      # 无旋转

    applied = 0
    for i, jname in joint_names:
        for pattern, angle in STANDING_POSE.items():
            if re.match(pattern, jname):
                qpos0[7 + (i - 1)] = angle
                applied += 1
                break

    data.qpos[:] = qpos0
    model.opt.gravity = (0.0, 0.0, 0.0)     # 零重力 = 牵引绳
    mujoco.mj_forward(model, data)

    print(f"\n✅ 模型加载成功！（已应用 {applied}/{len(joint_names)} 个关节的站立姿态）")
    print(f"  - 关节总数 (njnt):     {model.njnt}")
    print(f"  - 自由度数 (nq):        {model.nq}")
    print(f"  - 速度自由度 (nv):      {model.nv}")
    print(f"  - 执行器数 (nu):        {model.nu}")
    print(f"  - 刚体总数 (nbody):     {model.nbody}")
    print(f"  - 几何体总数 (ngeom):   {model.ngeom}")
    print(f"  - Site 总数 (nsite):    {model.nsite}")
    print(f"  - Sensor 总数 (nsensor): {model.nsensor}")

    # --- 启动 Viewer ---
    print("\n" + "=" * 80)
    print("🖥️  启动 MuJoCo Viewer（关闭窗口或按 Esc 退出）")
    print("   [4] 切换重力  [5] 复位姿态  [6] 打印关节角")
    print("   重力: OFF (牵引绳模式)")
    print("=" * 80)

    key_cb = _make_key_callback(model, data, qpos0, joint_names)
    viewer = mujoco.viewer.launch_passive(model, data, key_callback=key_cb)
    # launch_passive 不运行物理引擎，需要在循环中手动 step
    # 零重力模式下机器人悬浮，按 4 开启重力后会下落，按 5 复位
    while viewer.is_running():
        mujoco.mj_step(model, data, 1)
        viewer.sync()

if __name__ == "__main__":
    main()
