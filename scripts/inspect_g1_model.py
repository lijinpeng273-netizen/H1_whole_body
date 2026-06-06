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


def print_joints(model):
    """打印所有关节的名称、类型、限位范围、所属刚体"""
    joint_type_names = {
        mujoco.mjtJoint.mjJNT_FREE: "free",
        mujoco.mjtJoint.mjJNT_BALL: "ball",
        mujoco.mjtJoint.mjJNT_SLIDE: "slide",
        mujoco.mjtJoint.mjJNT_HINGE: "hinge",
    }
    print("\n" + "=" * 80)
    print("【关节列表】(共 {} 个可用关节)".format(model.njnt))
    print(f"  {'idx':<4s} {'name':<40s} {'type':<8s} {'range':<28s} {'body'}")
    print(f"  {'---':<4s} {'----':<40s} {'----':<8s} {'-----':<28s} {'----'}")
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name is None:
            continue
        jnt_type = joint_type_names.get(model.jnt_type[i], f"unk({model.jnt_type[i]})")
        if model.jnt_limited[i]:
            r = model.jnt_range[i]
            range_str = f"[{r[0]:.4f}, {r[1]:.4f}]"
        else:
            range_str = "unlimited"
        body_id = model.jnt_bodyid[i]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "world"
        print(f"  {i:<4d} {name:<40s} {jnt_type:<8s} {range_str:<28s} {body_name}")


def print_bodies(model):
    """打印所有刚体的名称、父刚体、索引"""
    print("\n" + "=" * 80)
    print("【刚体列表】(共 {} 个)".format(model.nbody))
    print(f"  {'idx':<4s} {'name':<40s} {'parent':<25s} {'root'}")
    print(f"  {'---':<4s} {'----':<40s} {'-------':<25s} {'----'}")
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "world"
        parent_id = model.body_parentid[i]
        parent_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id) or "world"
        root_marker = "*" if model.body_rootid[i] == i else ""
        print(f"  {i:<4d} {name:<40s} {parent_name:<25s} {root_marker}")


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
    print("\n" + "=" * 80)
    print("【几何体列表】(共 {} 个)".format(model.ngeom))
    print(f"  {'idx':<4s} {'name':<35s} {'type':<10s} {'body':<30s} {'group'}")
    print(f"  {'---':<4s} {'----':<35s} {'----':<10s} {'----':<30s} {'-----'}")
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "(unnamed)"
        geom_type = geom_types.get(model.geom_type[i], f"unk({model.geom_type[i]})")
        body_id = model.geom_bodyid[i]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "world"
        group = model.geom_group[i]
        print(f"  {i:<4d} {name:<35s} {geom_type:<10s} {body_name:<30s} {group}")


def print_sites(model):
    """打印所有 site 的名称和所属刚体"""
    print("\n" + "=" * 80)
    print("【Site 列表】(共 {} 个)".format(model.nsite))
    print(f"  {'idx':<4s} {'name':<30s} {'on body':<30s}")
    print(f"  {'---':<4s} {'----':<30s} {'-------':<30s}")
    for i in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i)
        body_id = model.site_bodyid[i]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "world"
        print(f"  {i:<4d} {name:<30s} {body_name:<30s}")


def print_sensors(model):
    """打印所有 sensor 信息"""
    print("\n" + "=" * 80)
    print("【Sensor 列表】(共 {} 个)".format(model.nsensor))
    print(f"  {'idx':<4s} {'name':<30s} {'attached to'}")
    print(f"  {'---':<4s} {'----':<30s} {'-----------'}")
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        obj_id = model.sensor_objid[i]
        obj_type = model.sensor_objtype[i]
        if obj_type == mujoco.mjtObj.mjOBJ_SITE:
            obj_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, obj_id) or "?"
        elif obj_type == mujoco.mjtObj.mjOBJ_BODY:
            obj_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, obj_id) or "?"
        else:
            obj_name = f"unk_objtype({obj_type})"
        print(f"  {i:<4d} {name:<30s} {obj_name}")


def main():
    print("=" * 80)
    print("  G1 机器人 MuJoCo 模型信息")
    print(f"  模型文件: {MJCF_PATH}")
    print("=" * 80)

    # 加载模型
    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    data = mujoco.MjData(model)

    print(f"\n✅ 模型加载成功！")
    print(f"  - 关节总数 (njnt):     {model.njnt}")
    print(f"  - 自由度数 (nq):        {model.nq}")
    print(f"  - 速度自由度 (nv):      {model.nv}")
    print(f"  - 执行器数 (nu):        {model.nu}")
    print(f"  - 刚体总数 (nbody):     {model.nbody}")
    print(f"  - 几何体总数 (ngeom):   {model.ngeom}")
    print(f"  - Site 总数 (nsite):    {model.nsite}")
    print(f"  - Sensor 总数 (nsensor): {model.nsensor}")
    print(f"  - 自由度 QPos0 范围:    [{model.qpos0.min():.3f}, {model.qpos0.max():.3f}]")

    # 打印各组件详细信息
    print_joints(model)
    print_bodies(model)
    print_geoms(model)
    print_sites(model)
    print_sensors(model)

    print("\n" + "=" * 80)
    print("  打印完成。")
    print("=" * 80)


if __name__ == "__main__":
    main()
