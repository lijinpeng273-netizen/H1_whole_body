from isaaclab.utils import configclass

from whole_body_tracking.robots.h1 import H1_ACTION_SCALE, H1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.config.h1.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg

"""
将抽象的 MDP 模板（TrackingEnvCfg）与具体的 H1 机器人参数缝合，
派生出 3 个训练变体（全传感器 / 仅板载 / 低频控制）。

H1 与 G1 的主要差异：
- H1 只有 torso_joint（Yaw 旋转），无 waist_roll/waist_pitch
- H1 脚踝只有 ankle_joint（Pitch），无 ankle_roll
- link 名称不同（如 H1 用 left_ankle_link，G1 用 left_ankle_roll_link）
- 骨盆初始高度 0.98m（G1 为 0.76m）
"""


@configclass
class H1FlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = H1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = H1_ACTION_SCALE

        # H1 锚点身体名（骨盆中心）
        self.commands.motion.anchor_body_name = "pelvis"

        # H1 需要跟踪的身体部位列表（这些 link 名称必须与 URDF 中的 link name 完全一致）
        # 新 URDF 无手部 link，臂末端为 elbow_link
        self.commands.motion.body_names = [
            "pelvis",
            # 左腿
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_link",
            # 右腿
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_link",
            # 躯干
            "torso_link",
            # 左臂
            "left_shoulder_roll_link",
            "left_elbow_link",
            # 右臂
            "right_shoulder_roll_link",
            "right_elbow_link",
        ]

        # 覆盖 G1 专属的终止条件身体名（父类 TrackingEnvCfg 中硬编码了 G1 link 名）
        self.terminations.ee_body_pos.params["body_names"] = [
            "left_ankle_link",
            "right_ankle_link",
            "left_elbow_link",
            "right_elbow_link",
        ]
        # 覆盖 undesired_contacts 奖励中的正则：排除脚踝和肘部，其余身体接触地面受罚
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [
            r"^(?!left_ankle_link$)(?!right_ankle_link$)(?!left_elbow_link$)(?!right_elbow_link$).+$"
        ]


@configclass
class H1FlatWoStateEstimationEnvCfg(H1FlatEnvCfg):
    """无状态估计变体：移除锚点位置和基座线速度观测（模拟板载传感器场景）"""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class H1FlatLowFreqEnvCfg(H1FlatEnvCfg):
    """低频控制变体：降低控制频率以匹配实际硬件通信频率"""

    def __post_init__(self):
        super().__post_init__()
        self.decimation = round(self.decimation / LOW_FREQ_SCALE)
        self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
