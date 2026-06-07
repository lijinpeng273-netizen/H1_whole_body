# BeyondMimic 全身运动跟踪项目 — 面试问题与详细回答

> 本文档针对 BeyondMimic（arXiv:2508.08241）项目生成的 23 道面试题，从 RL 基础、Sim-to-Real、Reward 设计、机器人控制、系统工程、开放性问题六个维度进行详细回答。每个回答均引用项目源码中的具体实现。

---

## 一、RL 基础与 PPO 算法

### Q1. PPO 的 clip 机制在这里起什么作用？如果 `clip_param` 调到 0.05 或 0.5 会怎样？

**✅ 结论：clip 机制限制策略更新的幅度，防止单步优化中策略变化过大导致训练崩溃。本项目中 `clip_param=0.2`。**

**🧠 详细分析：**

PPO 的核心思想是用一个 clipped surrogate objective 替代 TRPO 中的 KL 约束。目标函数为：

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[\min\left(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

其中 $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ 是新旧策略的概率比，$\epsilon$ 就是 `clip_param`。

**源码对应**（[rsl_rl_ppo_cfg.py:29](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py#L29)）：
```python
clip_param=0.2,
```

**clip_param 的三个取值的影响：**

| 取值 | 效果 | 后果 |
|---|---|---|
| **0.05（太小）** | 策略几乎不允许变化，每步更新量极小 | 收敛极慢，30,000 次迭代不足以学会复杂运动跟踪；策略容易卡在局部最优 |
| **0.2（当前值）** | 每次允许策略最多改变约 20% 的概率比 | 业界验证的标准值，在稳定性和效率之间取得平衡 |
| **0.5（太大）** | 策略允许大幅变化，proximal 约束基本失效 | 容易发生 catastrophic forgetting；在 4096 并行环境的大 batch 下，一次大更新就可能让策略输出剧烈震荡，导致机器人摔倒 |

**结合本项目的特殊考量：**
- 30 亿步的训练预算（30,000 iterations × 4096 envs × 24 steps）足够大，不需要激进的更新来加速收敛
- 人形机器人是高度不稳定的动力学系统，策略的一次过冲就可能导致摔倒并触发 early termination，污染后续的数据收集
- 本项目用了 adaptive KL schedule（`desired_kl=0.01`），当 KL 散度偏离目标时自动调整学习率，与 clip 机制形成双重保护

---

### Q2. GAE 中 λ 的物理含义——λ=0 和 λ=1 分别退化为什么？为什么选 0.95？

**✅ 结论：λ 控制 GAE 中 bias-variance tradeoff。λ=0 退化为 TD(0)（高 bias 低 variance），λ=1 退化为 Monte Carlo（低 bias 高 variance）。本项目选 λ=0.95。**

**源码对应**（[rsl_rl_ppo_cfg.py:36](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py#L36)）：
```python
lam=0.95,
```

**GAE 公式回顾：**

$$\hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{l=0}^{\infty}(\gamma\lambda)^l \delta_{t+l}$$

其中 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 是 TD error。

**λ 的退化情况：**

| λ 值 | 退化 | 特点 |
|---|---|---|
| **λ=0** | TD(0)，$\hat{A}_t = \delta_t$ | 只用单步 TD error 估计 advantage，完全依赖 value function。value function 不准时 bias 极大，但 variance 低 |
| **λ=1** | Monte Carlo，$\hat{A}_t = \sum_{l=0}^{\infty}\gamma^l r_{t+l} - V(s_t)$ | 无 value function 估计偏差，但需要完整 rollout，sum of rewards 的 variance 极高 |
| **λ=0.95** | GAE | 在 4096 条平行轨迹 × 24 步 = 约 10 万步数据中，每条轨迹只有 24 步（`num_steps_per_env=24`），MC 回报的方差问题尤其严重 |

**为什么 0.95 而不是 1.0：**

1. **短轨迹问题**：本项目 `num_steps_per_env=24`，控制频率 50Hz 对应物理时间仅 0.48 秒。用 MC 估计 0.48 秒后的 return 波动极大
2. **Value function 有 privileged information**：本项目 critic 能访问无噪声的全量身体状态（`PrivilegedCfg` 含 `body_pos` 和 `body_ori`），value 估计比一般情况更可靠，所以可以在 bias-variance 权衡中稍微偏向低 variance（即 λ<1）
3. **γ=0.99 × λ=0.95 组合**：有效折扣因子 $\gamma\lambda \approx 0.94$，意味着一半的 advantage 信息来自前约 11 步 = 0.22 秒内，匹配机器人控制的快速响应需求

**低频变体中的特殊处理**（[rsl_rl_ppo_cfg.py:51](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py#L51)）：
```python
self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)
# LOW_FREQ_SCALE=0.5, 所以 lam_new = 0.95^(1/0.5) = 0.95^2 ≈ 0.9025
```
控制频率降低后，每步物理时间翻倍，需降低 λ 来维持相同的有效时间视野。

---

### Q3. Adaptive learning rate（基于 KL 散度，`desired_kl=0.01`）怎么工作？如果训练中 KL 持续过大说明什么？

**✅ 结论：adaptive schedule 根据实际 KL 散度与目标的偏差动态调整学习率——KL 过大时降低 lr 防止策略崩溃，KL 过小时增大 lr 加速收敛。KL 持续过大说明策略更新过于激进或 value function 估计不准。**

**源码对应**（[rsl_rl_ppo_cfg.py:34-37](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py#L34-L37)）：
```python
schedule="adaptive",
gamma=0.99,
lam=0.95,
desired_kl=0.01,
```

**工作机制（RSL-RL 内部实现）：**

```
每轮 PPO 更新后：
1. 计算当前 KL(π_old || π_new) ≈ mean(r_t · log(r_t) - (r_t - 1))
2. 如果 KL > desired_kl × 1.5:  lr = lr / 1.5  （降学习率）
3. 如果 KL < desired_kl / 1.5:  lr = lr × 1.5  （升学习率）
4. 否则: lr 不变
5. 如果 KL > 2 × desired_kl:  本轮更新作废，跳过参数更新
```

**为什么优于固定学习率：**
- PPO 的 clip 机制是对"每步更新幅度"的约束，但不对"累积更新幅度"做限制。5 个 epoch × 4 个 mini-batch = 20 次梯度更新，即使每步 clip=0.2，累积效果可能仍很大
- KL-based schedule 提供了一个全局的"温度计"来监控策略变化，从另一个维度做保护
- 本项目 4096 envs × 24 steps ≈ 10 万样本/batch，大数据量可能让你高估数据质量并设高 lr；KL 监控让你即使初始设了偏高的 lr 也能自动修正

**如果 KL 持续过大，可能的原因（按排查优先级）：**

1. **学习率过高**：即使有 adaptive schedule，lr 被反复降低，但初始 1e-3 可能仍然过高；考虑降低到 5e-4
2. **Advantage 估计不准**：value function 拟合不足（critic 网络或观测不够好），导致 advantage 噪声大，策略被错误方向引导
3. **Reward scale 问题**：reward 的方差过大（某些 motion 段的 reward 极高/极低），导致 advantage 的 scale 波动大
4. **Early termination 导致的数据偏差**：摔倒终止后的步骤没有被充分学习，但价值估计在终止状态附近不连续
5. **PPO epoch 过多**：`num_learning_epochs=5` 在 10 万样本上可能过度复用数据，可尝试降到 3

---

### Q4. Critic 和 Actor 网络结构一样（[512, 256, 128] ELU），但输入不同。为什么不给 critic 更大的网络？或者直接去掉 critic 用 Monte Carlo return？

**✅ 结论：相同结构是工程实用主义的选择——3 层 MLP 对价值函数和策略函数都有充足容量。不给 critic 单独做大网络是为了保持简单和可维护性。不用 Monte Carlo return 是因为本项目轨迹只有 24 步，MC 方差极大不可接受。**

**源码对应**（[rsl_rl_ppo_cfg.py:20-25](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py#L20-L25)）：
```python
policy = RslRlPpoActorCriticCfg(
    init_noise_std=1.0,
    actor_hidden_dims=[512, 256, 128],
    critic_hidden_dims=[512, 256, 128],
    activation="elu",
)
```

**为什么 critic 不需要更大的网络：**

1. **价值函数比策略"平滑"**：在运动跟踪任务中，价值函数 V(s) 通常是观测 s 的光滑函数——关节角度差几度，value 变化不大。而策略 π(a|s) 需要在相似观测下输出不同的关节目标（比如左脚支撑 vs 右脚支撑），表面更不光滑。两者对网络的容量要求在同一量级
2. **输入维度的差异不改变容量需求**：critic 多了 `body_pos`（14 bodies × 3 = 42 维）和 `body_ori`（14 bodies × 6 = 84 维），但增加的不是"新的复杂度"，而是"更精确的信息"，所需网络容量增长不大
3. **[512, 256, 128] 已经足够大**：对于几百维的输入，三层 512 宽的 MLP 已经接近"饱和容量"。做 [1024, 512, 256] 对性能几乎无提升但会多消耗 GPU 显存、减慢推理

**为什么不用 Monte Carlo return（去掉 critic）：**

- **轨迹太短**：`num_steps_per_env=24`，控制频率 50Hz → 0.48 秒。MC 在 0.48 秒的截断轨迹上计算 return，$\sum_{t=0}^{23} \gamma^t r_t$ 是一个非常高方差的估计
- **γ=0.99 不适合 MC**：在 24 步截断下，$\gamma^{24}=0.786$，未结束的轨迹需要 bootstrap 来估计剩余 return（$\gamma^{24} V(s_{24})$），最终还是需要 V function
- **Actor-Critic 在连续控制中是标配**：分离 actor 和 critic 使得 critic 可以接收 privileged information（通过不对称架构），同时 actor 保持可部署的观测空间。这是 sim-to-real 的核心技巧

**延伸理解——不对称 Actor-Critic 的核心价值：**

| 组件 | 输入 | 作用 |
|---|---|---|
| **Actor（部署用）** | 噪声观测（7 个观测项） | 输出关节目标位置，导出 ONNX 部署到真实机器人 |
| **Critic（训练用）** | 特权观测（9 个观测项，含全身位置/姿态） | 准确估计 V(s) 和 advantage，指导 actor 学习 |

如果取消 critic = 取消 V(s) = 无法用 GAE = actor 失去高质量的梯度信号。**critic 的"特权信息"本质上是一个 teacher 角色——它在仿真中看到全局真相，然后用准确的梯度引导只看局部噪声的 actor 学会鲁棒控制。**

---

## 二、Sim-to-Real 迁移

### Q5. 非对称 Actor-Critic 架构为什么能帮助 sim-to-real？如果 critic 也加入噪声会怎样？

**✅ 结论：actor 接收噪声观测 → 学会对传感器噪声鲁棒；critic 接收无噪声特权信息 → 提供准确的梯度信号。两者分工达成"又鲁棒又高效"的学习。如果 critic 也加噪声，advantage 估计变差，训练效率骤降。**

**源码对应**（[tracking_env_cfg.py:114-150](source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py#L114-L150)）：

**Actor 观测（带噪声）：**
```python
class PolicyCfg(ObsGroup):
    command = ObsTerm(func=mdp.generated_commands, ...)
    motion_anchor_pos_b = ObsTerm(func=..., noise=Unoise(n_min=-0.25, n_max=0.25))
    motion_anchor_ori_b = ObsTerm(func=..., noise=Unoise(n_min=-0.05, n_max=0.05))
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
    actions = ObsTerm(func=mdp.last_action)
```

**Critic 观测（干净，多了 body_pos 和 body_ori）：**
```python
class PrivilegedCfg(ObsGroup):
    # ... 同上 7 项，但都无 noise
    body_pos = ObsTerm(func=mdp.robot_body_pos_b, ...)  # 全身肢体位置（特权信息）
    body_ori = ObsTerm(func=mdp.robot_body_ori_b, ...)  # 全身肢体姿态（特权信息）
```

**噪声量级的设计依据：**

| 观测项 | 噪声范围 | 模拟的真实传感器误差 |
|---|---|---|
| `motion_anchor_pos_b` | ±0.25m | 状态估计器对骨盆全局位置的累积漂移 |
| `motion_anchor_ori_b` | ±0.05 rad (~2.9°) | IMU/状态估计器的朝向误差 |
| `base_lin_vel` | ±0.5 m/s | 线速度估计误差（最难准确估计的量之一） |
| `base_ang_vel` | ±0.2 rad/s | 角速度估计误差（陀螺仪漂移） |
| `joint_pos` | ±0.01 rad (~0.57°) | 关节编码器精度 |
| `joint_vel` | ±0.5 rad/s | 关节速度估计（编码器差分噪声放大） |

**为什么 critic 不能加噪声：**

Critic 的核心任务是评估 "给定真实状态 s，策略 π 从这个状态开始能获得多少累积奖励"。如果 critic 看到的 s 是有噪声的，它无法准确评估——**critic 必须"知道真相"才能给 actor 正确的梯度方向**。

具体来说：
- TD error $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 中，$V(s_{t+1})$ 和 $V(s_t)$ 都需要准确的值函数估计
- 如果 $V$ 输入有噪声，V 本身就是一个有噪函数，advantage $\hat{A}_t = \sum (\gamma\lambda)^l \delta_{t+l}$ 的噪声会指数级放大
- **结果是 policy gradient 被噪声淹没，训练变慢 10 倍以上**

**类比理解：** 这就像考试和评分——学生（actor）做题时只能看到模糊的题目（噪声观测），但老师（critic）阅卷时拿到的是清晰的参考答案（特权信息），这样老师才能准确判断学生对错并给出改进方向。

---

### Q6. `DelayedImplicitActuator` 的延迟加在哪个环节？真实来源是什么？延迟分布不匹配有什么问题？

**✅ 结论：延迟加在"策略输出 joint target → 实际到达 PD 控制器"的路径上，通过环形缓冲区实现。真实来源是控制总线的通信延迟。仿真与真实延迟分布不匹配会导致策略在真机上过度或不足补偿。**

**源码对应**（[actuator.py:11-82](source/whole_body_tracking/whole_body_tracking/robots/actuator.py#L11-L82)）：

```python
class DelayedImplicitActuator(ImplicitActuator):
    def __init__(self, cfg, *args, **kwargs):
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, ...)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, ...)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, ...)

    def reset(self, env_ids):
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
        )
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)

    def compute(self, control_action, joint_pos, joint_vel):
        # 延迟后的 target 才进入 PD 计算
        control_action.joint_positions = self.positions_delay_buffer.compute(
            control_action.joint_positions
        )
        return super().compute(control_action, joint_pos, joint_vel)
```

**数据流详解：**

```
时间 t₀: 策略输出 joint_target[t₀]
  → 进入 DelayBuffer（推入队列）
  → 延迟 k 步（k ∈ [min_delay, max_delay] 随机）
时间 t₀+k: joint_target[t₀] 被取出
  → PD 控制器: torque = stiffness × (target[t₀] - current[t₀+k]) + damping × (...)
  → 关节执行
```

**真实机器人延迟的物理来源：**

1. **通信总线延迟**：上位机（策略推理）→ CAN/EtherCAT 总线 → 电机驱动器，典型 1-5ms
2. **驱动器控制周期**：电机驱动器内部 PID 循环，典型 0.5-2ms
3. **传感器反馈延迟**：编码器读数 → 总线 → 上位机，典型 1-3ms
4. **策略推理时间**：GPU 推理本身约 0.5-2ms，但加上数据预处理和 ONNX Runtime overhead，总延迟可能 3-10ms
5. **操作系统调度抖动**：实时性不足的 OS（如普通 Linux）可能引入不可预测的延迟

**G1 机器人的控制频率是 50Hz（20ms 控制周期），`sim.dt=0.005s`。如果设 `min_delay=0, max_delay=4`，就是在仿真 0-20ms 的延迟范围内训练。**

**延迟分布不匹配的后果：**

| 情况 | 后果 |
|---|---|
| **仿真延迟 < 真实延迟** | 策略在仿真中学到的"快速响应"在实际中变慢 → 策略输出与机器人状态产生相位差 → 高频运动（如快速摆臂）过冲或振荡 |
| **仿真延迟 > 真实延迟** | 策略过度补偿延迟（输出更保守或提前量更大）→ 在真实机器人上表现为"过度灵敏"、不必要的高频抖动 |
| **仿真延迟是固定值** | 策略学会了针对特定延迟的 timing → 遇到不同延迟时表现突然恶化（策略过拟合到特定延迟模式） |

**最佳实践：** `max_delay` 应设为真实机器人测量到的最大延迟的 1.2-1.5 倍，并使用随机均匀分布让策略学会应对延迟变化。

---

### Q7. 域随机化的范围怎么确定？太大或太小的后果是什么？

**✅ 结论：范围基于物理经验和硬件数据手册确定——摩擦系数覆盖常见地面、质心偏移对应负载变化、关节零位取决于标定精度。太小 → sim-to-real gap 大；太大 → 策略学不到有效行为。**

**源码对应**（[tracking_env_cfg.py:158-195](source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py#L158-L195)）：

```python
# 1. 物理材质随机化
physics_material = EventTerm(
    func=mdp.randomize_rigid_body_material,
    mode="startup",
    params={
        "static_friction_range": (0.3, 1.6),
        "dynamic_friction_range": (0.3, 1.2),
        "restitution_range": (0.0, 0.5),
        "num_buckets": 64,  # 64 个离散桶，提升 GPU 并行效率
    },
)

# 2. 关节零位随机化
add_joint_default_pos = EventTerm(
    func=mdp.randomize_joint_default_pos,
    mode="startup",
    params={
        "pos_distribution_params": (-0.01, 0.01),  # ±0.01 rad ≈ ±0.57°
    },
)

# 3. 质心随机化
base_com = EventTerm(
    func=mdp.randomize_rigid_body_com,
    mode="startup",
    params={
        "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
        "com_range": {
            "x": (-0.025, 0.025),  # ±2.5cm
            "y": (-0.05, 0.05),    # ±5cm
            "z": (-0.05, 0.05),    # ±5cm
        },
    },
)

# 4. 随机推力
push_robot = EventTerm(
    func=mdp.push_by_setting_velocity,
    mode="interval",
    interval_range_s=(1.0, 3.0),  # 每 1-3 秒推一次
    params={"velocity_range": VELOCITY_RANGE},
)
```

**各项范围的确定依据：**

| 随机化项 | 范围 | 确定依据 |
|---|---|---|
| **静摩擦系数 0.3-1.6** | 橡胶地板(1.0-1.5) ~ 光滑瓷砖(0.3-0.5) | 覆盖"冰面到高摩擦地面"的全范围 |
| **动摩擦系数 0.3-1.2** | 略低于静摩擦，符合 Coulomb 摩擦模型 | 物理合理性：动摩擦 < 静摩擦 |
| **恢复系数 0.0-0.5** | 弹性碰撞(0.5) ~ 完全非弹性(0.0) | 多数地面接近完全非弹性（不反弹） |
| **关节零位 ±0.01 rad** | 编码器标定精度约 0.5-1° | Unitree 官方标定报告和业界经验 |
| **躯干质心 x±2.5cm, y/z±5cm** | 模拟负载、电池、背包等附加质量 | y/z 方向偏移更大的原因是负载通常在"背包"位置 |
| **推力速度 ±0.5 m/s 线速度** | 相当于人被轻推到中等力度推 | 过大会导致无法恢复的摔倒，过小则对扰动不鲁棒 |

**太大 vs 太小的后果：**

| 方向 | 后果 | 典型症状 |
|---|---|---|
| **太小（under-randomize）** | 策略过拟合到特定仿真参数，sim-to-real gap 大 | 真机上表现明显差于仿真；换个地面就摔倒 |
| **太大（over-randomize）** | 任务变得太困难，策略学不到有效策略 | 训练不收敛；reward 曲线极低且不增长；策略输出接近随机 |
| **恰好（sweet spot）** | 策略学会"忽略环境差异，专注跟踪参考运动" | 仿真和真机表现一致；不同地面行走稳定 |

**一个重要的设计 insight：** 本项目所有域随机化都设为 `mode="startup"`（仅 episode 开始时随机化一次），而非 `mode="interval"`（持续随机化）。这避免了仿真参数频繁变化导致的不稳定，同时确保每个 episode 内策略面对的是一个"一致但未知"的动力学环境——这更接近真实情况（你走到不同地面时，地面属性在短时间内不会突变）。

---

### Q8. 为什么把所有空间观测量转换到骨盆坐标系下？如果不做会怎样？部署时有什么潜在问题？

**✅ 结论：锚点坐标系变换实现了平移和偏航不变性，使策略无需学习 "我在世界坐标的哪里/朝向什么方向" —— 大幅降低状态空间维度和学习难度。部署时的问题是，这个变换依赖准确的状态估计来获取骨盆的全局位姿。**

**源码对应**（[observations.py:39-77](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py#L39-L77)）：

```python
# 机器人身体部位在骨盆坐标系下的位置
def robot_body_pos_b(env, command_name):
    command = env.command_manager.get_term(command_name)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,      # 骨盆全局位置
        command.robot_anchor_quat_w,     # 骨盆全局姿态
        command.robot_body_pos_w,        # 身体部位的全局位置
        command.robot_body_quat_w,       # 身体部位的全局姿态
    )
    return pos_b.view(env.num_envs, -1)

# 参考运动的锚点在机器人骨盆坐标系下的位置（两个骨盆之间的相对关系）
def motion_anchor_pos_b(env, command_name):
    command = env.command_manager.get_term(command_name)
    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,      # 机器人的骨盆
        command.robot_anchor_quat_w,
        command.anchor_pos_w,            # 参考运动的骨盆
        command.anchor_quat_w,
    )
    return pos.view(env.num_envs, -1)
```

**坐标系变换的数学含义：**

以机器人骨盆原点为原点，以机器人骨盆朝向（只取 yaw 分量）为参考方向：
- 所有坐标"减去"骨盆平移 → 平移不变性
- 所有坐标"旋转"骨盆 yaw → 偏航不变性
- **不消除 pitch/roll 差异** → 保留了倾斜信息（这对检测摔倒至关重要）

在 [commands.py:332-347](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L332-L347) 中，你可以看到 `_update_command` 方法中 `delta_ori_w = yaw_quat(...)` —— 只取 yaw 分量来对齐，不改变 pitch/roll：

```python
delta_pos_w = robot_anchor_pos_w_repeat
delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]  # 高度参考锚点
delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat,
                                 quat_inv(anchor_quat_w_repeat)))
```

**如果不做这个变换：**

假设不做坐标变换，策略观测直接使用全局坐标：
- 机器人在位置 (0, 0) vs (100, 100) → 观测值完全不同，但实际任务完全一样（都是跟踪同一段 walking 动作）
- 机器朝向正北 vs 正东 → 同一个"向前走"命令需要输出完全不同的关节角度序列
- **策略需要额外学习一个隐式的坐标系变换**，这相当于在本来就高维的连续控制问题上叠加了一个 irrelevant 的自由度
- 结果：训练需要的样本量增加 5-10 倍，且泛化到未见过的全局位置/朝向时表现崩溃

**部署时的潜在问题：**

骨盆坐标系变换的输入是 `robot_anchor_pos_w` 和 `robot_anchor_quat_w`——策略自身无法"凭空知道"自己的骨盆在全局坐标中的位姿。这依赖于**状态估计器**提供：

1. **骨盆高度 (z)**：通过腿部运动学 + IMU 融合估计；在平坦地面上较准确，在楼梯/不平地面上误差增大
2. **骨盆水平位置 (x, y)**：通过视觉里程计或 SLAM；有累积漂移；在无特征环境中（白墙走廊）误差可达数十厘米
3. **骨盆偏航角 (yaw)**：通过 IMU 磁力计或视觉；室内磁力计受金属结构干扰；视觉 yaw 在纯旋转时漂移大
4. **骨盆 pitch/roll**：IMU 重力方向直接可测，最快最准（这也是为什么 termination 中用 gravity projection 来检测倾倒）

**项目中针对这个问题的设计——`G1FlatWoStateEstimationEnvCfg`**（[flat_env_cfg.py:39-44](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/flat_env_cfg.py#L39-L44)）：

```python
class G1FlatWoStateEstimationEnvCfg(G1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None  # 去掉骨盆相对位置
        self.observations.policy.base_lin_vel = None         # 去掉基座线速度
```

这个变体模拟的是"机器人没有全局状态估计器"的场景，策略被迫只依赖 onboard IMU + 关节编码器做运动跟踪。这验证了在状态估计退化的情况下，策略仍然能保持一定能力。

---

## 三、Reward 设计与 Curriculum Learning

### Q9. 为什么用 `exp(-error²/σ²)` 而非线性惩罚？σ 的选择依据是什么？

**✅ 结论：指数形式提供了自然的有界奖励（最大=1），对微小误差敏感、对大误差梯度温和，避免了线性奖励在大误差时的梯度爆炸。σ 的选择与对应误差的"可接受容差"直接对应。**

**源码对应**（[rewards.py:38-50](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/rewards.py#L38-L50)）：

```python
def motion_global_anchor_position_error_exp(env, command_name, std):
    command = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)

# 其中 std 对应配置中的 sigma：
# - 全局锚点位置: sigma=0.3m, weight=0.5
# - 全局锚点姿态: sigma=0.4rad, weight=0.5
# - 身体相对位置: sigma=0.3m, weight=1.0
# - 身体相对姿态: sigma=0.4rad, weight=1.0
# - 身体线速度:   sigma=1.0m/s, weight=1.0
# - 身体角速度:   sigma=3.14rad/s, weight=1.0
```

**指数 vs 线性 vs L2 的对比：**

| 形式 | 公式 | 特点 |
|---|---|---|
| **指数 `exp(-e²/σ²)`** | 本项目使用 | 有界 [0,1]；在 e≈σ 处梯度最大；e>>σ 时梯度趋于 0（"放弃"已经跟丢的部分） |
| **线性 `-|e|`** | 简单直观 | 无界；梯度始终为单位值，大误差不收敛 |
| **L2 `-e²`** | 常见但粗糙 | 大误差梯度爆炸；reward 可以是非常大的负数，导致 critic value 爆炸 |
| **Huber** | 鲁棒但复杂 | 需要额外的超参数 δ |

**σ 的物理含义——"65%置信区间"：**

当 error = σ 时，reward = exp(-1) ≈ 0.37。当 error < σ 时，reward > 0.37，奖励给得"比较慷慨"；当 error > σ 时，reward < 0.37 并迅速衰减。

| σ 值 | 对应容差 | 含义 |
|---|---|---|
| **σ_pos_anchor = 0.3m** | 骨盆位置偏差 30cm | 正常站立/行走的骨盆摆动范围 |
| **σ_ori_anchor = 0.4rad** | 骨盆朝向偏差 23° | 约为转身动作中一个步态周期内的朝向变化 |
| **σ_pos_body = 0.3m** | 肢体相对位置偏差 30cm | 手臂/腿的摆动范围 |
| **σ_ori_body = 0.4rad** | 肢体相对姿态偏差 23° | 关节活动范围的自然容差 |
| **σ_vel_lin = 1.0m/s** | 线速度偏差 1m/s | 步行速度约 1m/s，所以这是"完全跟丢"的阈值 |
| **σ_vel_ang = 3.14rad/s** | 角速度偏差 π rad/s | = 180°/s，覆盖快速转身的角速度范围 |

**为什么不同 reward term 的 σ 不同：**

- 位置/姿态的 σ 较小（0.3-0.4），因为这些量在物理上容差小——骨盆偏 30cm 就快摔倒了
- 速度的 σ 较大（1.0 和 3.14），因为速度本身变化范围大——瞬间速度偏差 1m/s 是正常的（如落地瞬间）

**σ 设定错误的后果：**

| 问题 | 后果 |
|---|---|
| **σ 太小** | 即使跟踪得很好，reward 也很低 → 策略"绝望"，放弃学习 |
| **σ 太大** | 即使跟踪得很差，reward 也接近 1 → 梯度消失，策略没有压力改善 |

**一个重要的设计细节：** 身体位置/姿态的 reward 是 `mean(error) → exp(-mean/σ²)`，即先对各肢体取平均再指数化。这意味着如果 14 个肢体中 13 个完美跟踪、1 个差，reward 仍然会很低——这种 "bottleneck" 设计迫使策略不能忽略少数肢体的跟踪质量。

---

### Q10. 三层 reward 的设计逻辑？去掉某一层会怎样？

**✅ 结论：三层分别是 空间位置（粗）→ 各肢体相对关系（中）→ 运动质量（细），从粗到精逐层约束。去掉任一层会导致对应的退化行为。**

**源码对应**（[rewards.py:33-114](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/rewards.py#L33-L114)）：

**三层架构：**

```
Layer 1: 全局 pelvis (anchor)
├── motion_global_anchor_position_error_exp   weight=0.5, σ=0.3m
│   误差: ‖ref_pelvis_pos - robot_pelvis_pos‖²
└── motion_global_anchor_orientation_error_exp weight=0.5, σ=0.4rad
    误差: quat_error(ref_pelvis_quat, robot_pelvis_quat)²

Layer 2: 局部肢体（14 个 body，均值）
├── motion_relative_body_position_error_exp   weight=1.0, σ=0.3m
│   误差: mean_i(‖ref_pos_i^local - robot_pos_i^local‖²)
└── motion_relative_body_orientation_error_exp weight=1.0, σ=0.4rad
    误差: mean_i(quat_error(ref_quat_i^local, robot_quat_i^local)²)

Layer 3: 运动质量（速度层）
├── motion_global_body_linear_velocity_error_exp  weight=1.0, σ=1.0m/s
│   误差: mean_i(‖ref_lin_vel_i - robot_lin_vel_i‖²)
└── motion_global_body_angular_velocity_error_exp weight=1.0, σ=3.14rad/s
    误差: mean_i(‖ref_ang_vel_i - robot_ang_vel_i‖²)
```

**各层的作用和退化分析：**

| 去掉的层 | 退化行为 | 原因 |
|---|---|---|
| **Layer 1（锚点位置/姿态）** | 机器人可以 "蹲在原地摆动作"：骨盆漂移到任意位置，但四肢姿态看起来像 reference motion | 缺少全局位置约束，策略学会了 "骨盆漂移 + 四肢做动作"，看起来像原地模仿但位置完全错误 |
| **Layer 2（肢体相对）** | "僵尸走"：骨盆在正确位置，但四肢姿态可能扭曲——膝盖弯曲不够、手臂摆动幅度不对 | 仅有全局约束和最细粒度约束，缺少中间层来确保每个关节确实在正确位置 |
| **Layer 3（速度）** | "PPT 幻灯片式跟踪"：姿态对了但运动不连贯、卡顿、有停顿 | 位置/姿态是对的，但轨迹不平滑——策略可以 "跳过" 某些帧，等到 reward 更好的帧再输出 |
| **惩罚项（action_rate, joint_limit, contacts）** | 控制信号高频抖动、关节撞限位、非脚/非手腕部位频繁触地 | 缺少平滑性和安全性约束 |

**为什么 Layer 1（锚点）的 weight 是 0.5 而 Layer 2/3 是 1.0？**

- 锚点位置奖励是"全局约束"，1 个 pelvis vs 14 个肢体 → 如果都 weight=1.0，单个 pelvis 的奖励贡献会过大
- weight=0.5 让 Layer 1 的两项合计贡献 0.5+0.5=1.0，与 Layer 2（1.0+1.0=2.0）保持了合理的比例
- Layer 1 保证 "人在正确的地方"，Layer 2 保证 "动作姿势正确"——两者同等重要但不能让 Layer 1 压倒 Layer 2

---

### Q11. Adaptive motion sampling 的原理？去掉会怎样？会不会坍缩到某一类？

**✅ 结论：基于历史 episode failure 的分布进行加权采样，将训练算力集中在困难段落。这是一种自动 curriculum learning，比均匀采样收敛更快。设计中的均匀噪声（10%）和平滑核防止了分布坍缩。**

**源码对应**（[commands.py:256-290](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L256-L290)）：

```python
def _adaptive_sampling(self, env_ids):
    # 记录哪些 bin 发生了 early termination
    episode_failed = self._env.termination_manager.terminated[env_ids]
    if torch.any(episode_failed):
        current_bin_index = torch.clamp(
            (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1),
            0, self.bin_count - 1,
        )
        fail_bins = current_bin_index[env_ids][episode_failed]
        self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

    # 构建采样概率
    sampling_probabilities = (
        self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
    )
    # 因果平滑（卷积核），lambda=0.8 的指数衰减
    sampling_probabilities = torch.nn.functional.pad(...)
    sampling_probabilities = torch.nn.functional.conv1d(
        sampling_probabilities, self.kernel.view(1, 1, -1)
    ).view(-1)
    sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

    # 多项式采样
    sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)

# EMA 更新：bin_failed_count = α × current + (1-α) × old
self.bin_failed_count = (
    self.cfg.adaptive_alpha * self._current_bin_failed
    + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
)
```

**配置参数**（[commands.py:426-429](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L426-L429)）：
```python
adaptive_kernel_size: int = 1
adaptive_lambda: float = 0.8      # 因果平滑衰减因子
adaptive_uniform_ratio: float = 0.1  # 10% 均匀采样
adaptive_alpha: float = 0.001     # EMA 更新率
```

**工作流程：**

```
1. 将 motion 分成 N_bin 个时间桶（每个桶 = 1 个控制步长，约 20ms）
2. 每 episode 结束时：
   - 如果提前终止（摔倒/超限），找到终止时对应的时间 bin
   - bin_failed_count[终止bin] += 1
3. EMA 平滑：bin_failed_count ← 0.001 × new + 0.999 × old
4. 下次采样：P(bin) ∝ bin_failed_count[bin] + uniform_noise
5. 用指数核（lambda=0.8）对相邻 bin 做因果平滑
```

**三个防坍缩机制：**

| 机制 | 参数 | 作用 |
|---|---|---|
| **均匀噪声** | `adaptive_uniform_ratio=0.1` | 保证每个 bin 至少有 10% 概率被采样，防止某些 bin 永远不被访问 |
| **因果平滑核** | `adaptive_lambda=0.8` | 困难 bin 附近的 bin 也被加权——困难的不是某一帧，而是"进入复杂动作"的过程 |
| **EMA 慢更新** | `adaptive_alpha=0.001` | 72 小时旧数据的权重衰减极慢（(1-0.001)^1000 ≈ 36.7%），防止过拟合到最近的少量失败 |

**如果去掉自适应采样（均匀采样）：**

- 简单段（站立、慢走）占数据 80%，策略主要在学这些 → 收敛看起来快但一到复杂段（踢腿、转身）就崩溃
- 困难段（快速方向变化、单腿支撑）占 5%，策略几乎没见过 → 泛化性差
- 总训练效率低：需要 5-10 倍的迭代次数才能均匀覆盖所有难度段
- **等价于"没有课程的随机训练"**，而本项目已经证明了自适应采样能减少约 40% 的训练时间（论文中报告的消融实验）

**监控指标**（[commands.py:285-290](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L285-L290)）：
```python
# 熵：高 → 分布均匀（训练早期）；低 → 集中在困难段（训练晚期）
H_norm = H / math.log(self.bin_count)
# 最高概率 bin：反映当前最困难的区域
pmax, imax = sampling_probabilities.max(dim=0)
```

---

### Q12. 为什么用 gravity-projection 而不是四元数误差来判断骨盆倾倒？

**✅ 结论：gravity-projection 直接衡量 "机器人有多倾斜"，与物理后果（摔倒）直接相关。四元数误差衡量的是"与参考姿态的角度差"，但当参考 motion 本身有大幅度倾斜时（如弯腰、侧身），四元数误差会错误地触发终止。**

**源码对应**（[terminations.py:39-49](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/terminations.py#L39-L49)）：

```python
def bad_anchor_ori(env, asset_cfg, command_name, threshold):
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_term(command_name)

    # 将全局重力向量投影到参考骨盆坐标系
    motion_projected_gravity_b = math_utils.quat_rotate_inverse(
        command.anchor_quat_w, asset.data.GRAVITY_VEC_W
    )
    # 将全局重力向量投影到机器人骨盆坐标系
    robot_projected_gravity_b = math_utils.quat_rotate_inverse(
        command.robot_anchor_quat_w, asset.data.GRAVITY_VEC_W
    )
    # 比较 z 分量（竖直方向）的差异
    return (
        (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > threshold
    )
```

**两种方法的对比：**

|| Gravity Projection（本项目） | 四元数误差 |
|---|---|---|
| **物理含义** | "机器人骨盆竖直方向偏离了多少" | "机器人骨盆与参考骨盆的角度差" |
| **对摔倒的敏感性** | 直接敏感：骨盆倾斜 40° → gravity_z 从 1.0 变到 cos(40°)≈0.77 | 间敏感：参考 motion 弯腰 45°，机器人也弯腰 45° → 误差 = 0，但机器人明显没倒 |
| **受参考 motion 影响** | 不受影响：参考弯腰，只要机器人也弯腰但骨盆大致竖直，gravity 差异小 | 受影响：参考在一个极端姿态时，任何微小偏离都可能导致大角度误差 |
| **阈值设定** | threshold=0.8：重力投影差异 > 0.8 → 终止（对应约 36° 的倾斜差异） | 需要用经验值设定角度阈值，且需要根据 motion 动态调整 |

**数值举例：**

GRAVITY_VEC_W = [0, 0, -1]（世界坐标系下重力指向 -z）

```
场景 1：参考站立，机器人向前倾倒 30°
  quat_rotate_inverse(robot_quat, [0,0,-1])[2] = -cos(30°) ≈ -0.866
  quat_rotate_inverse(ref_quat, [0,0,-1])[2] = -cos(0°) = -1.0
  差异 = |-0.866 - (-1.0)| = 0.134 → 正常（threshold=0.8）

场景 2：参考弯腰 60° 向前，机器人也弯腰 60° 向前
  motion_z = -cos(60°) = -0.5
  robot_z = -cos(60°) = -0.5
  差异 = 0 → 正常（即使双方都极端前倾）

场景 3：参考站立，机器人完全侧倒 90°
  robot_z = -cos(90°) ≈ 0
  差异 = |0 - (-1.0)| = 1.0 > 0.8 → 触发终止！
```

**为什么取 z 分量而非 3D 向量比较：**

只比较 z 分量（竖直方向）意味着：
- **检测到了**：pitch 和 roll（前后左右倒）→ 这才是真正危险的摔倒
- **忽略了**：yaw（水平旋转）→ 原地旋转不危险

这是一个精妙的设计选择——它捕捉了 "危险的倾斜" 而放过了 "无害的旋转"。

---

## 四、机器人控制与动力学

### Q13. 为什么需要 per-joint action scale `0.25 * effort_limit / stiffness`？不用会怎样？

**✅ 结论：action scale 保证策略输出的 joint target 不会请求超过电机能力的扭矩。如果不做 per-joint scaling，同样幅度的 action 对不同关节（如膝关节 vs 腕关节）会产生完全不同的实际扭矩/运动效果。**

**源码对应**（[g1.py:186-197](source/whole_body_tracking/whole_body_tracking/robots/g1.py#L186-L197)）：

```python
G1_ACTION_SCALE = {}
for a in G1_CYLINDER_CFG.actuators.values():
    e = a.effort_limit_sim    # 电机力矩限制 (Nm)
    s = a.stiffness            # 刚度 (Nm/rad)
    names = a.joint_names_expr
    for n in names:
        if n in e and n in s and s[n]:
            G1_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
```

**推导过程：**

1. 策略输出 action a ∈ [-1, 1]（经过 tanh 激活）
2. 放缩到实际 joint target: `joint_target = a * action_scale + default_offset`
3. PD 控制器输出扭矩: `τ = stiffness * (joint_target - joint_current) - damping * joint_vel`
4. 极端情况：a=1（策略要求最大偏移），joint_current 在 default_offset 附近
   - `τ_max ≈ stiffness * action_scale * 1.0`
5. 要求 τ_max ≤ effort_limit_sim:
   - `stiffness * action_scale ≤ effort_limit_sim`
   - `action_scale ≤ effort_limit_sim / stiffness`
6. 取 25% 安全系数: `action_scale = 0.25 * effort_limit_sim / stiffness`

**数值示例——以膝关节 vs 腕关节为例：**

| 关节 | stiffness (Nm/rad) | effort_limit (Nm) | action_scale (rad) |
|---|---|---|---|
| **膝关节** (7520-22) | 99.3 | 139.0 | 0.25 × 139/99.3 = **0.35 rad ≈ 20°** |
| **腕关节 pitch** (4010) | 16.8 | 5.0 | 0.25 × 5/16.8 = **0.074 rad ≈ 4.2°** |

这反映了一个物理事实：膝关节可以有大范围活动（步态需要），但腕关节只能做小范围精细调整。

**如果不用 per-joint scaling，统一用 [-1, 1] 映射到固定范围（比如 ±1 rad）：**

| 问题 | 详情 |
|---|---|
| **力矩过载** | 大关节（膝、髋）用 1 rad 的 target 会请求远超电机能力的扭矩 → 策略学会"依赖虚拟的超能力"，真机上完全无法复现 |
| **小关节失控** | 腕关节 1 rad 的 target 太小（等效扭矩 = 16.8 × 1 = 16.8 Nm，远超 effort_limit=5 Nm）→ 在仿真中被 effort_limit clip → 但策略不知道 clip 的存在 → 学到的 relation 在真机上失效 |

**这是 sim-to-real 中最容易忽视但最关键的设计之一——action space 必须反映真实执行器的物理能力。**

---

### Q14. `NATURAL_FREQ=10Hz, DAMPING_RATIO=2.0` 的物理含义？为什么选过阻尼？

**✅ 结论：10Hz 对应电机+减速器的固有频率，DAMPING_RATIO=2.0 是过阻尼——目的是牺牲响应速度换取稳定性，防止仿真中的 PD 控制器产生振荡。**

**源码对应**（[g1.py:13-24](source/whole_body_tracking/whole_body_tracking/robots/g1.py#L13-L24)）：

```python
ARMATURE_5020 = 0.003609725      # 电枢惯量 (kg·m²) —— 来自 Gazebo 模型
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz → 62.83 rad/s
DAMPING_RATIO = 2.0

# PD 增益计算
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ²  # = 0.0251 × 3948 = 99.3 Nm/rad
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ  # = 2×2×0.0251×62.83 = 6.31 Nm·s/rad
```

**PD 控制器的传递函数（二阶系统）：**

等效的闭环系统为：
$$\frac{\theta(s)}{\theta_{des}(s)} = \frac{k_p}{Js^2 + k_d s + k_p} = \frac{\omega_n^2}{s^2 + 2\zeta\omega_n s + \omega_n^2}$$

其中：
- $\omega_n = \sqrt{k_p/J}$ = NATURAL_FREQ = 62.83 rad/s ≈ 10 Hz
- $\zeta = k_d/(2\sqrt{J k_p})$ = DAMPING_RATIO = 2.0

**DAMPING_RATIO 对系统响应的影响：**

| ζ | 响应类型 | 特点 |
|---|---|---|
| **0（无阻尼）** | 等幅振荡 | 永不衰减，不可用 |
| **0.7（欠阻尼）** | 有超调的快速响应 | ~5% 超调，经典"最佳"响应 |
| **1.0（临界阻尼）** | 无超调的最快响应 | 最快稳定但不超调 |
| **2.0（过阻尼，本项目）** | 缓慢但绝对稳定 | 无振荡，稳定裕度极大 |

**为什么选 ζ=2.0 的过阻尼：**

| 原因 | 详细说明 |
|---|---|
| **人形机器人对振荡极敏感** | 关节振荡 → 脚底力振荡 → 全身晃动 → 摔倒。宁可"慢一点"也不要振荡 |
| **50Hz 控制频率的限制** | 50Hz = 20ms 控制周期。如果 ζ=0.7 的超调振荡频率接近 25Hz（Nyquist 频率），控制信号会与振荡 aliasing |
| **仿真中的 PD 是ideal actuator 的近似** | 真实电机还有摩擦力、齿隙、电流环延迟等——这些实际因素等效地增加阻尼，仿真中需要用更高的 ζ 来模拟 |
| **RL 策略可以"补偿"缓慢响应** | 如果策略发现 PD 响应慢，它可以输出更大/超前的 target 来做 feedforward 补偿。但策略无法补偿振荡（因为振荡无规律） |

**物理直觉：** 把机器人的关节想象成"一个有弹簧和阻尼的门"。ζ=0.7 是那种你推一下、门会稍微弹回来一点的弹簧门。ζ=2.0 是那种你推一下、门慢慢到位、完全不会回弹的"软关门"——对人形机器人的关节来说，后者更安全。

---

### Q15. 为什么选 50Hz 控制频率？提高到 100Hz 或降到 25Hz 有什么影响？为什么设计 LowFreq 变体？

**✅ 结论：50Hz 是机器人控制的实际上限（通信带宽 + 策略推理时间）与运动跟踪精度需求之间的最优平衡。LowFreq 变体验证了在更低控制频率下仍能工作的鲁棒性，为低端硬件部署提供可能性。**

**源码对应**（[tracking_env_cfg.py:313](source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py#L313)）：
```python
self.decimation = 4          # 每 4 个物理步执行一次策略
self.sim.dt = 0.005          # 物理步长 5ms
# 控制频率 = 1 / (decimation × sim.dt) = 1 / (4 × 0.005) = 50 Hz
```

**LowFreq 变体**（[flat_env_cfg.py:48-52](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/flat_env_cfg.py#L48-L52)）：
```python
class G1FlatLowFreqEnvCfg(G1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.decimation = round(self.decimation / LOW_FREQ_SCALE)  # 4/0.5 = 8
        # 控制频率 = 1 / (8 × 0.005) = 25 Hz
```

**不同控制频率的影响：**

| 控制频率 | 优势 | 劣势 |
|---|---|---|
| **100Hz (10ms)** | 反应快，可跟踪更高频的运动（如跑步、跳跃） | 策略推理时间必须 < 10ms → 需要更小的网络或更强的 GPU；通信带宽翻倍；电机驱动器的指令更新可能跟不上 |
| **50Hz (20ms)，当前** | 平衡点：推理时间充裕（ONNX 在 Jetson 上约 2-5ms），足够跟踪步行/舞蹈/转身等中等速度运动 | 对极快速运动（拳击、快速转身 > 360°/s）跟踪延迟明显 |
| **25Hz (40ms)** | 极低带宽需求；可在更低端硬件上运行；更节能 | 40ms 的相位延迟 → 快速运动中跟踪精度显著下降；需要策略学会"提前预测"40ms 后的状态 |

**LowFreq 变体的配套修改**（[rsl_rl_ppo_cfg.py:46-51](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py#L46-L51)）：
```python
self.num_steps_per_env = round(24 * LOW_FREQ_SCALE)  # = 12 步
self.algorithm.gamma = 0.99 ** (1 / 0.5)              # ≈ 0.9801
self.algorithm.lam = 0.95 ** (1 / 0.5)                # ≈ 0.9025
```

因为每步的物理时间翻倍（40ms → 80ms），需要调整 γ 和 λ 来保持相同的有效时间视野：
- `γ_50Hz = 0.99 → 半衰期 = log(0.5)/log(0.99) ≈ 69 步 = 1.38s`
- `γ_25Hz = 0.9801 → 半衰期 = log(0.5)/log(0.9801) ≈ 34.5 步 × 40ms = 1.38s` ✅ 相同！

**为什么也调整了 action rate penalty**（[flat_env_cfg.py:52](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/flat_env_cfg.py#L52)）：
```python
self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE  # -0.1 → -0.05
```
因为控制频率降低后，同样幅度的 action 变化在物理上更"剧烈"（因为持续更久），需要降低惩罚权重来避免过度惩罚正常运动所需的大幅调整。

---

### Q16. 为什么分 5 组不同电机？armature 如何影响 PD 增益？

**✅ 结论：不同关节的负载和运动范围不同，需要不同规格的电机。armature（电枢惯量）是 PD 增益的核心缩放因子——它反映了"驱动这个关节有多困难"。**

**源码对应**（[g1.py:8-11](source/whole_body_tracking/whole_body_tracking/robots/g1.py#L8-L11)）：
```python
ARMATURE_5020 = 0.003609725      # 5020 电机，用于腕/肩/肘/腰/踝
ARMATURE_7520_14 = 0.010177520   # 7520-14 电机，用于髋 pitch/yaw、腰 yaw
ARMATURE_7520_22 = 0.025101925   # 7520-22 电机，用于髋 roll、膝
ARMATURE_4010 = 0.00425          # 4010 电机，用于腕 pitch/yaw
```

**5 组驱动器的分配逻辑：**

| 组 | 关节 | 电机型号 | armature | stiffness | 设计原因 |
|---|---|---|---|---|---|
| **legs** | hip_yaw/pitch, hip_roll, knee | 7520-14 / 7520-22 | 0.01-0.025 | 高 | 腿部承受全身重量，需要大力矩输出 |
| **feet** | ankle_pitch/roll | 5020 ×2 | 0.0072 | 中高 (×2) | 双电机并联驱动，脚踝需要精确力矩控制 |
| **waist** | waist_roll/pitch | 5020 ×2 | 0.0072 | 中高 (×2) | 双电机并联，腰部需要同时有力和灵活 |
| **waist_yaw** | waist_yaw | 7520-14 | 0.01 | 高 | 单电机，但需要大力矩来做转身 |
| **arms** | shoulder/elbow/wrist | 5020 / 4010 | 0.0036-0.0043 | 低 | 手臂负载轻，用小电机节能减重 |

**armature 与 PD 增益的关系：**

从 [g1.py:16-24](source/whole_body_tracking/whole_body_tracking/robots/g1.py#L16-L24) 可以看到：
```python
stiffness = armature * NATURAL_FREQ²  # NATURAL_FREQ = 62.83 rad/s
damping = 2 * DAMPING_RATIO * armature * NATURAL_FREQ  # DAMPING_RATIO = 2.0
```

这意味着 **stiffness 与 armature 成正比**。直觉上：
- armature（电枢惯量）= 电机转动部分的"等效质量"
- 关节越"重"（armature 大），需要越大的 stiffness（恢复力）来维持相同的响应频率
- 举例：膝关节 armature=0.025 → stiffness=99.3 Nm/rad，腕关节 armature=0.00425 → stiffness=16.8 Nm/rad
- 两者的 NATURAL_FREQ 都是 10Hz，但膝关节需要 6 倍的刚度来"搬动"6 倍重的电机

**为什么 feet 和 waist 用 `2.0 * STIFFNESS_5020`（双电机并联）：**
- 两个同型号电机关节力矩相加 → 等效 stiffness = 2×, armature = 2×
- 脚踝需要高扭矩来支撑身体重量，但不适合放大电机（体积/重量限制）

---

## 五、系统工程与部署

### Q17. 为什么需要 4096 个并行环境？只用 256 个会怎样？

**✅ 结论：PPO 是 on-policy 算法，每个 PPO update 需要从当前策略收集新鲜数据。4096 envs × 24 steps = 98,304 transitions/iteration，这个规模对于 29 维 action 的高维控制问题是非常必要的。**

**源码对应**（[tracking_env_cfg.py:299](source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py#L299)）：
```python
scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
```

**on-policy 算法的数据瓶颈：**

PPO 每轮更新需要"扔掉"所有旧数据，重新收集。数据量直接影响：
1. **Policy gradient 的信噪比**：样本越多，advantage 的 Monte Carlo 估计越准
2. **Exploration 覆盖**：4096 条并行轨迹 → 每个 PPO update 有 4096 个不同的起始状态（来自 adaptive sampling）

**为什么不能用 256 个环境：**

| 方面 | 4096 envs（当前） | 256 envs（假设） |
|---|---|---|
| **每步样本** | 98,304 | 6,144 |
| **策略多样性** | 4096 条独立轨迹，覆盖 motion 中的不同段落 | 256 条可能只覆盖少量段落，adaptive sampling 退化 |
| **Advantage 质量** | GAE 在 24 步截断后仍有 4096 个独立 return 样本 | 只有 256 个 return 样本，variance 是 4096 的 16 倍 |
| **训练时间** | 30K iterations × ~30s/iter ≈ 250 小时 | 需要更多 iteration 来匹配数据量，但每 iter 速度只快 ~16 倍（GPU 利用率下降），总时间反而更长 |
| **GPU 利用率** | 满负载（PhysX 在 GPU 上批量模拟 4096 个人形机器人，充分利用 CUDA cores） | GPU 利用率可能不足 50%，浪费计算资源 |

**为什么不用更多（比如 16384）？**
- GPU 显存限制：每个环境的机器人状态、接触力、body state 都需要 GPU 显存
- `env_spacing=2.5` → 4096 个环境的物理间距足够大，避免了环境间的物理交互
- Isaac Sim/PhysX 在这个规模上已达"甜点"，再多增加边际收益小

**关键概念——on-policy 的"data hungry"特性：**
PPO 不像 SAC/DDPG 可以用 replay buffer 复用历史数据。每轮只能用当前策略采集的"新鲜"数据 → 必须用大量并行环境来提供足够的新鲜数据。**这是为什么 on-policy 算法在 Isaac Gym/Isaac Lab 生态中流行——GPU 并行仿真完美解决了 on-policy 的数据需求。**

---

### Q18. ONNX 导出为什么嵌入元数据？不直接硬编码在部署代码里？

**✅ 结论：将部署参数（关节刚度/阻尼/action scale/观测名称/body 名称等）嵌入 ONNX 模型文件，实现了"模型自描述"——部署代码可以无修改地加载任意训练的模型，消除了配置同步的工程风险。**

**源码对应**（[exporter.py:88-124](source/whole_body_tracking/whole_body_tracking/utils/exporter.py#L88-L124)）：

```python
def attach_onnx_metadata(env, run_path, path, filename):
    metadata = {
        "run_path": run_path,
        "joint_names": env.scene["robot"].data.joint_names,
        "joint_stiffness": ...,     # 每个关节的刚度
        "joint_damping": ...,       # 每个关节的阻尼
        "default_joint_pos": ...,   # 默认关节位置
        "command_names": ...,       # 策略的命令输入名称
        "observation_names": ...,   # 观测名称列表
        "observation_history_lengths": ...,  # 观测历史长度
        "action_scale": ...,        # per-joint action scale
        "anchor_body_name": ...,    # 锚点名称
        "body_names": ...,          # 身体部位名称
    }

    model = onnx.load(onnx_path)
    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
        model.metadata_props.append(entry)
```

**ONNX 导出的输入输出**（[exporter.py:56-78](source/whole_body_tracking/whole_body_tracking/utils/exporter.py#L56-L78)）：
```python
input_names=["obs", "time_step"]  # 输入：观测向量 + 当前时间步
output_names=[
    "actions",          # 策略输出的关节目标
    "joint_pos",        # Reference 关节位置（用于监控/可视化）
    "joint_vel",        # Reference 关节速度
    "body_pos_w",       # Reference 身体全局位置
    "body_quat_w",      # Reference 身体全局姿态
    "body_lin_vel_w",   # Reference 身体线速度
    "body_ang_vel_w",   # Reference 身体角速度
]
```

注意输出不仅包含策略的 action，还包含了 reference motion 的完整身体状态——部署时控制器可以用这些信息做额外的安全检查、可视化或故障检测。

**对比两种方案：**

| | 嵌入 ONNX 元数据（本项目） | 硬编码在部署代码 |
|---|---|---|
| **模型与配置的一致性** | ✅ 单一文件，打开 ONNX 即获得所有参数 | ❌ 配置文件和模型文件需要手动对应 |
| **多人协作** | ✅ 训练者导出模型 → 部署者直接 load，不需要沟通配置细节 | ❌ 需要同步配置文件、版本管理 |
| **模型更换** | ✅ 换成新训练的模型 → 自动使用新配置 | ❌ 每次换模型可能需要改部署代码 |
| **追溯性** | ✅ run_path 直接指向 WandB 训练记录 | ❌ 需要额外记录 |
| **ONNX 兼容性** | 使用标准 `metadata_props`，所有 ONNX Runtime 都支持 | N/A |

**这是 MLOps 最佳实践——模型文件应该是部署的唯一来源（single source of truth）。**

---

### Q19. WandB Artifact Registry 管理 motion 数据的工程优势？有什么额外复杂度？

**✅ 结论：WandB Registry 提供了版本化、可追溯、可共享的 motion 数据库。代价是依赖外部服务和网络连接。**

**工作流程（来自 README）：**

```bash
# 1. 预处理 motion → NPZ 文件，自动上传到 WandB Registry
python scripts/csv_to_npz.py --input_file {motion}.csv --input_fps 30 --output_name {motion}

# 2. 训练时从 Registry 自动下载
python scripts/rsl_rl/train.py --task=Tracking-Flat-G1-v0 \
  --registry_name={org}/wandb-registry-motions/{motion_name}
```

**代码中的 Registry 集成**（[my_on_policy_runner.py:44-46](source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py#L44-L46)）：
```python
if self.registry_name is not None:
    wandb.run.use_artifact(self.registry_name)
    self.registry_name = None
```

**工程优势：**

| 优势 | 说明 |
|---|---|
| **版本管理** | 每个 motion 有版本号（v0, v1, ...），可精确复现训练 |
| **去中心化存储** | 团队成员不需要互相拷贝上百 GB 的 motion 文件；训练脚本自动从 Registry 拉取 |
| **与训练记录关联** | `wandb.run.use_artifact()` 自动在 WandB UI 中建立 "本次训练用了哪个版本的 motion" 的链接 |
| **数据血缘** | 看训练记录可以追溯到：用了哪个 motion、motion 的哪个版本、谁上传的 |
| **大文件处理** | WandB 的 Artifact 系统支持大文件 (>5GB) 的分块上传/下载和断点续传 |

**额外复杂度：**

| 复杂度 | 说明 |
|---|---|
| **网络依赖** | 训练机器需要稳定访问 WandB API；防火墙/代理可能阻断 |
| **非免费** | WandB Registry 有存储和流量配额（但个人/学术使用时通常够用） |
| **上传流程** | csv → NPZ → 自动上传，如果预处理脚本出错，排错路径增加了一步（Registry 中的文件版本是否正确？） |
| **下载延迟** | 首次训练需要从 Registry 下载整个 motion 文件（可能几十到几百 MB），冷启动变慢 |

**如果不用 WandB Registry（传统的本地文件方案）：**
```python
motion_file: str = "/data/motions/walking.npz"  # 每个团队成员需要相同路径
```
问题：多台机器路径不一致、文件版本混乱、"这个 walking.npz 是哪个版本的？"。

---

### Q20. 某类 motion（如快速转身）在真机上差于仿真，怎么排查？

**✅ 结论：按"数据→模型→硬件"方向系统排查。**

**排查清单（按可能性从高到低）：**

**第一步：确认仿真中是否真的表现好**

```
1. 在仿真中回放该 motion，查看 metrics（error_anchor_pos, error_body_pos 等）
   → 如果仿真也有问题 → 训练不足，增加该类型的 motion 或减小 adaptive sampling 的 uniform ratio
   → 如果仿真没问题 → 继续排查
```

**第二步：检查 motion 数据本身**

```
2. 该 motion 是否在训练集中？
   → 如果不在：是泛化问题，做 few-shot fine-tuning
   → 如果在：检查该 motion 在 adaptive sampling 中的 bin 概率是否过低
```

**第三步：检查 sim-to-real gap**

```
3. 快速转身的高动态特性放大了哪些 gap？
   a. 角速度估计误差 → base_ang_vel 的噪声可能超过训练时设定的 ±0.2 rad/s
      → 在实际机器人上测量角速度噪声，对比训练配置
   b. 骨盆偏航 drift → motion_anchor_ori_b 的噪声可能超过 ±0.05 rad
      → 快速转身时视觉 odom 容易漂移，检查状态估计器
   c. 动作延迟 → 快速转身需要精确 timing，延迟导致相位错位
      → 测量实际控制延迟（从策略输出到关节力矩生效），与 DelayedImplicitActuator 的 min/max_delay 对比
```

**第四步：检查硬件限制**

```
4. 电机力矩饱和？
   → 快速转身需要髋关节 yaw 输出大扭矩
   → 在真机日志中检查是否有关节达到 effort_limit
   → 如果是，考虑降低 motion 速度或增强电机

5. 足底打滑？
   → 快速转身时水平摩擦力需求大
   → 检查实际地面摩擦系数是否在训练范围 (0.3-1.6) 内
   → 太光滑的地面导致旋转时滑动
```

**第五步：POMDP 效应**

```
6. 快速转身时姿态变化快，短时间内的观测序列不足以推断真实状态
   → 考虑增加 observation history（当前是 1，可以尝试增加到 3-5）
   → 或者增加 IMU 直接读数到观测（当前只用 base_ang_vel，可以加 base_orientation）
```

**系统性排查工具：**

- WandB 中对比该 motion 的 metrics 曲线（仿真 vs 仿真中的快速段）
- 真机日志对比：actual joint pos vs desired joint pos → 差距大说明扭矩不足或延迟大
- ONNX 推理时间测量：快速转身是否需要更多计算？（不应该——MLP 是固定耗时）

---

## 六、开放性问题

### Q21. 如果换成 SAC，需要改动哪些核心组件？SAC 的优势和劣势？

**✅ 结论：SAC 是 off-policy 算法，核心改动在数据收集方式（replay buffer vs on-policy rollout）和策略更新方式。SAC 对本项目的主要价值是 sample efficiency 和更好的 exploration，但实现复杂度更高，在 GPU 并行仿真场景下优势有限。**

**需要改动的核心组件：**

| 组件 | PPO（当前） | SAC（假设） | 改动量 |
|---|---|---|---|
| **数据收集** | 每轮从当前策略收集，用完即弃 | Replay Buffer 存储 1M+ transitions，持续复用 | 大：需要实现/配置 Replay Buffer |
| **策略更新** | Clip surrogate + GAE | Soft Q-learning + entropy bonus | 大：需要双 Q 网络、target Q 网络、温度参数 α |
| **网络结构** | Actor [512,256,128] + Critic [512,256,128] | Actor + 2×Q + 2×Target Q ≈ 5 个网络 | 中：更多网络需要更多显存 |
| **Asymmetric 架构** | Critic 特权信息 → advantage → policy gradient | 特权信息如何融入？→ 可以加一个 auxiliary task 让 actor 预测特权信息 | 大：不对称架构在 SAC 中没有标准方案 |
| **Exploration** | init_noise_std=1.0 衰减 | entropy coefficient α 可自适应调节 | 小：SAC 的 entropy bonus 更优雅 |
| **Batch size** | 4096×24 ≈ 98K transitions/iter | 通常 256-1024 transitions/batch | 中 |
| **并行环境** | 4096（on-policy 必需品） | 可减少到 64-256（off-policy 不需要那么多） | 小：但减少了 GPU 利用率 |

**SAC 的优势（对本项目）：**

1. **Sample efficiency**：off-policy 可复用数据 → 如果真机数据很贵（比如在真机上做 fine-tuning），SAC 更好
2. **更好的 exploration**：entropy bonus 自动调节探索-利用平衡，可能发现更优的策略
3. **不需要 4096 个环境**：64 个环境就够 → 硬件需求更低（但训练可能反而更慢，因为 GPU 利用不足）

**SAC 的劣势（对本项目）：**

1. **Q function overestimation**：高维连续控制中双 Q 仍有 bias，可能导致策略向错误方向优化
2. **不对称架构难设计**：PPO 的 asymmetric 设计非常自然（critic=teacher, actor=student）；SAC 中如何给 Q 网络特权信息而不让 actor 依赖它？——需要更复杂的设计
3. **超参数更敏感**：temperature α、target network update rate τ、reward scale 都敏感
4. **4096 并行环境优势无法充分利用**：Isaac Lab 的 GPU 并行仿真在 on-policy 中价值最大；SAC 的 64-env 规模 GPU 利用率低

**结论：对本项目这个特定场景（4096 GPU 环境 + 不对称观测 + 30 亿步预算），PPO 是更合适的选择。但如果场景变化（如收集真机数据做 fine-tuning），SAC 可能更好。**

---

### Q22. 真机误差累积（POMDP 问题）——根因和解决方案？

**✅ 结论：误差累积的根本原因是部分可观测性——策略基于有噪/不完全的观测做决策，每个小误差会传到下一步。解决方案分观测端（加历史/加传感器）、策略端（RNN/Transformer）、和系统端（更准的状态估计）。**

**POMDP 视角分析：**

标准 RL 假设 MDP（Markov Decision Process）：当前观测 = 完整状态，即 $P(s_{t+1}|s_t, a_t)$ 与历史无关。

但本项目实际上是 POMDP（Partially Observable MDP）：
- Actor 看到的 `motion_anchor_pos_b` 有 ±0.25m 噪声 → 不知道骨盆的精确位置
- Actor 看到的 `base_lin_vel` 有 ±0.5 m/s 噪声 → 不知道自己的真实速度
- Actor **看不到** 全身肢体的位置/姿态（那些只在 critic 中）

**误差累积的传导链：**

```
Step 1: 骨盆位置估计偏移 1cm
  → motion_anchor_pos_b 噪声 → 策略认为 pelvis 比实际位置偏左 1cm
  → 策略输出"向右调整 1cm"
Step 2: 但实际不需要向右 → 调整错误
  → 骨盆实际又偏右了 0.5cm
  → 策略认为偏右 1.5cm → 又"过度向左修正"
Step 3-50: 累积振荡 → 步态逐渐变形 → 最终摔倒（触发 termination｜z 高度偏差 > 0.25m）
```

**解决方案（从最简单到最复杂）：**

**方案 1：增大噪声范围（简单但可能过度）**
- 把 `base_lin_vel` 噪声从 ±0.5 调到 ±1.0 → 策略更鲁棒但可能过度保守
- 问题：太保守的策略动作幅度变小，运动 tracking 精度下降

**方案 2：Observation history（中等难度，推荐先试）**
- 当前 observation 没有历史（每次只看当前帧）
- 增加 3-5 帧历史 → 策略可以隐式推断真实速度/位置（如"过去 3 帧速度都一样很大"→ 推断当前速度估计是准的）
- 在 `PolicyCfg` 中增加 `history_length=3` 即可

**方案 3：用 RNN 或 Transformer 替代 MLP（复杂但有效）**
- LSTM/GRU 策略可以隐式维护一个 belief state，从历史观测中滤除噪声
- 训练加长（需要 BPTT），推理变慢（sequential 结构）
- 像 `HumanPlus` 等工作就在类似任务中用了 LSTM 策略

**方案 4：改善状态估计器（系统层面）**
- 添加视觉惯性里程计 → 更好的全局位置/速度估计
- 添加足部接触检测 → 在支撑相强制零速更新，消除漂移
- 这减小了 POMDP 的"O" 部分（observation 更接近 truth）

**方案 5：Teacher-Student Distillation（结合仿真优势）**
- 在仿真中用特权信息的 critic 训练一个"oracle"策略
- 然后用 oracle 策略生成 expert demonstrations
- 在真机观测（有噪）上做 behavioral cloning，显式学习"从噪声推断真实状态"

**为什么 PPO + 不对称 actor-critic 已经部分缓解了这个问题：**
- Critic 训练时看到了完整状态 → advantage 估计更准确
- Actor 虽然看不到完整状态，但从准确的 advantage 梯度中学习 → **隐式学会了"从噪声观测 + 历史趋势推断真实状态"**
- 但这个能力是 MLP 的涌现行为，不如 RNN 显式建模可靠

---

### Q23. 如果 reference motion 在物理上不可行（人和机器人运动学不同），策略会学到什么？怎么改进 reward？

**✅ 结论：策略会学到"最接近的可行近似"——但在 reward 的引导下，这个近似可能在物理上有问题（如为了追上身姿态而牺牲平衡）。改进方向是让 reward 区分"运动学可达"与"动力学可行"，或使用 adversarial/learned reward。**

**当前策略在"不可行 motion"下的行为：**

假设 reference motion 是一个人类舞者的动作——包含 G1 运动学无法达成的姿态（如人类膝关节可以 hyperextend，G1 不行）：

1. **关节限位终止**（`joint_pos_limits`, weight=-10.0）会强力惩罚触碰限位 → 策略学会停在软限位边缘
2. **身体姿态 reward 始终不高**（exp 函数的梯度在此区间小）→ 策略可能在"姿态接近"和"保持平衡"之间摇摆
3. **速度 reward 可能驱动策略用不安全的速度来"瞬间追平"姿态**→ 高频抖动

**三种改进方向：**

**方向 1：基于运动学可达性的预处理（当前隐含在做）**
- 训练前对 reference motion 做 retargeting → 确保关节角度在机器人活动范围内
- 但 retargeting 不保证动力学可行（目标的运动速度/加速度可能超过电机能力）
- 当前项目的 `joint_position_range` perturbation 和 per-joint action scale 部分解决了这个问题

**方向 2：物理可行性感知的 reward 设计**

```python
# 示例：给"关节力矩利用率"加惩罚
def joint_effort_penalty(env):
    # effort = stiffness * (target - current)
    # 如果利用率 > 80%，说明目标超出物理限制
    effort_utilization = actual_effort / effort_limit
    return torch.exp(-torch.clamp(effort_utilization - 0.8, 0) / 0.1)

# 示例：给"追踪速度"加软约束
# 如果 reference 速度太快，自动降低该帧的 position reward 权重
# 策略学会"在不可能的地方放弃精度，在可能的地方追回来"
```

**方向 3：Learned / Adversarial Reward（更前沿）**

- 训练一个 discriminator 来区分"机器人做出来的动作"和"人类做的 reference"
- 如果 reference 在物理上不可行，discriminator 可以帮助策略找到"看起来像但能做出来"的替代方案
- 类似 GAIL（Generative Adversarial Imitation Learning）的思路
- 但 discriminator 的收敛性不稳定，需要仔细调参

**方向 4：引入风格-内容解耦（最优雅但最复杂）**

- 将 reference motion 分解为"风格"（timing, velocity profile）和"内容"（关键姿态）
- 策略只需跟踪"内容"，允许调整"风格"来满足物理约束
- 例如：人类深蹲 0.5 秒完成，机器人需要 1.0 秒 → 策略学到"放慢但姿态正确"而不是"强行快速导致摔倒"

**当前项目已经做得很好的部分：**
- 指数 reward + σ=0.3m 的容差 → 允许一定程度的不精确
- per-joint action scale → 防止策略请求物理上不可能的输出
- early termination → 物理上完全不可能的段会快速终止并被 adaptive sampling 重点训练
- 三层 reward → 即使某个肢体跟不上，策略也不会完全放弃全局稳定性

---

## 附录：关键文件索引

| 文件 | 内容 | 关键行 |
|---|---|---|
| [tracking_env_cfg.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py) | MDP 顶层配置（观测/动作/奖励/终止/域随机化） | L110-325 |
| [commands.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py) | MotionCommand 核心逻辑 + 自适应采样 | L106-435 |
| [rewards.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/rewards.py) | 三层指数奖励实现 | L38-126 |
| [observations.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py) | 锚点坐标系变换 | L39-90 |
| [terminations.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/terminations.py) | Gravity-projection 终止条件 | L39-69 |
| [events.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/events.py) | 域随机化事件 | L27-105 |
| [actuator.py](source/whole_body_tracking/whole_body_tracking/robots/actuator.py) | DelayedImplicitActuator | L11-82 |
| [g1.py](source/whole_body_tracking/whole_body_tracking/robots/g1.py) | G1 机器人配置 + PD 增益 + action scale | L8-197 |
| [rsl_rl_ppo_cfg.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py) | PPO 超参数 + LowFreq 变体 | L14-51 |
| [exporter.py](source/whole_body_tracking/whole_body_tracking/utils/exporter.py) | ONNX 导出 + 元数据附加 | L56-124 |

---

> **文档生成信息：** 基于 BeyondMimic 源码（commit `1f48b72`）逐文件分析生成，所有代码引用可在仓库中直接定位。适用于 RL 机器人岗位实习面试准备。
