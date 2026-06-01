from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

"""
rewards.py 定义了全身运动跟踪任务的核心奖励函数
6 个基于指数误差的运动跟踪奖励（覆盖位置/姿态/速度三个层级）
和 1 个足部触地时间奖励。另外 3 个奖励（action_rate_l2、joint_pos_limits、undesired_contacts）
来自 Isaac Lab 内置函数库，由 __init__.py 通过 from isaaclab.envs.mdp import * 统一导入。

所有 6 个运动跟踪奖励使用相同的函数形式：
r = exp(-error² / σ²)

层级一：锚点/骨盆，保证保证机器人整体在正确的空间位置
层级二：身体各部位相对位置/姿态，保证四肢、头、躯干的姿态正确
层级三：身体各部位线速度/角速度，保证运动质量（流畅性、自然性）
"""

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

#工具函数：根据命令项的 body_names 和可选的 body_names 参数，返回要计算奖励的身体索引列表
def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]

#===========层级一：全局锚点奖励（位置和姿态）===========
#全局锚点位置误差奖励
#             误差: ‖参考锚点位置 - 机器人锚点位置‖²
# │   │   ├── 奖励: exp(-error / σ²), σ = 0.3m
# │   │   └── 权重: 0.5 (来自 tracking_env_cfg)
def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)

#全局锚点姿态误差奖励
# │       ├── 误差: quat_error(参考锚点姿态, 机器人锚点姿态)²
# │       ├── 奖励: exp(-error / σ²), σ = 0.4 rad
# │       └── 权重: 0.5
def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)

#===========层级二：身体部位相对级奖励 (中等粒度, 多部位均值)（位置和姿态）===========
#相对锚点位置误差奖励
# │   │   ├── 误差: ║相对位置参考 - 机器人相对位置║²
# │   │   │   └── 在锚点相对坐标系中比较
# │   │   ├── 聚合: mean(各部位误差) 再 exp
# │   │   ├── 奖励: exp(-mean_error / σ²), σ = 0.3m
# │   │   └── 权重: 1.0
def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)

#相对锚点姿态误差奖励
# │       ├── 误差: quat_error(相对姿态参考, 相对姿态实际)²
# │       ├── 聚合: mean(各部位姿态误差) 再 exp
# │       ├── 奖励: exp(-mean_error / σ²), σ = 0.4 rad
# │       └── 权重: 1.0
def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)

#===========层级三：身体部位速度级奖励 (最细粒度, 捕获运动质量)（线速度和角速度）===========
#身体部位线速度误差奖励
# │   │   ├── 误差: ‖参考线速度 - 机器人线速度‖²
# │   │   ├── 聚合: mean(各部位速度误差) 再 exp
# │   │   ├── 奖励: exp(-mean_error / σ²), σ = 1.0 m/s
# │   │   └── 权重: 1.0
def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)

#身体部位角速度误差奖励
# │       ├── 误差: ‖参考角速度 - 机器人角速度‖²
# │       ├── 聚合: mean(各部位角速度误差) 再 exp
# │       ├── 奖励: exp(-mean_error / σ²), σ = 3.14 rad/s
# │       └── 权重: 1.0
def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)

#===========额外奖励：足部触地时间奖励===========
# │       ├── 检测: 足部首次离地 + 上次接触时间 < 阈值
# │       ├── 奖励: 统计满足条件的足部数量
# │       └── 用途: 鼓励正确的步态周期 (着地时间不过长)
# 实质上是鼓励机器人正确地交替脚步
def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward
