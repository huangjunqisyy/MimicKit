# G1 SMP Phase 1 Design

## Goal

打通 G1 上的 SMP 训练链路，使仓库能够完成以下流程：

1. 使用 G1 locomotion 数据集训练 SMP 扩散先验。
2. 使用训练好的先验作为风格奖励，在仿真中训练 G1 的 velocity walking policy。
3. 在测试模式下验证策略能在给定速度命令下稳定行走，并保持与数据集一致的自然步态。

本阶段只覆盖仿真中的端到端训练链路，不覆盖论文中的真实机器人部署设定。

## Scope

本阶段包含：

- 新增一个独立的 `task_velocity` 环境，用于速度跟踪与朝向控制。
- 将 humanoid SMP 的局部观测约定对齐到 G1 形体。
- 为 G1 新增 SMP prior 配置、RL env 配置、agent 配置和启动参数文件。
- 打通 `dataset -> prior -> policy` 的训练与测试命令。

本阶段不包含：

- 论文中的 `67D actor` 本体感受观测。
- 非对称 actor-critic 或 privileged critic。
- 真实机器人 domain randomization 细节。
- 真实机器人控制接口或部署逻辑。

## Background

当前仓库中：

- SMP 主链路已经存在，见 `mimickit/envs/smp_env.py`、`mimickit/learning/smp_agent.py`。
- G1 已有 DeepMimic、AMP、ADD、LCP 配置。
- 现有 SMP 任务配置只覆盖 humanoid。

因此本阶段的核心不是改造 SMP 奖励算法，而是为 G1 补齐一条与现有 SMP 主链路兼容的任务环境和配置组合。

## Phase Boundary

Phase 1 的目标是以最少代码改动打通链路，优先保证兼容现有实现：

- 沿用现有 SMP reward 计算逻辑。
- 沿用现有 TinyMDM prior 训练逻辑。
- 沿用现有 PPO/SMP agent 结构。
- 仅新增 G1 专用的 task env 和相关配置。

这意味着 policy 和 critic 在本阶段仍共享同一份完整仿真观测。

## Observation Alignment

### Policy Observation

G1 的 policy observation 使用与 humanoid SMP 相同的局部观测约定，但按 G1 的运动学结构展开。

环境配置固定为：

- `global_obs: False`
- `root_height_obs: True`
- `enable_phase_obs: False`
- `enable_tar_obs: False`
- `disc_dof_vel_obs: False`

基础角色观测由以下部分组成：

- `root_height`: 1
- `root_rot` 的 6D 表示: 6
- `root_vel`: 3
- `root_ang_vel`: 3
- 非根 joint rotation 的 6D 表示: `30 * 6 = 180`
- `dof_vel`: 29
- `key_bodies` 相对 root 的局部位置: `5 * 3 = 15`

基础角色观测总计 `237D`。

任务观测新增：

- `target planar velocity` 在角色局部坐标系下的表示: 2

因此 `task_velocity` 下的 G1 policy observation 总维度为 `239D`。

说明：

- G1 的 `29 DOF` 对应可动自由度。
- `30` 个非根 joint rotation 特征中包含一个固定的 `head_link` 节点，因此 joint pose 表征维度与 DOF 数不同。

### SMP Prior Observation

SMP prior 与 `r_smp` 使用的是 `disc_obs`，不是 policy obs。

保持以下设置：

- `num_disc_obs_steps: 10`
- `disc_dof_vel_obs: False`

对 G1，每个时间步的 `disc_obs` 组成如下：

- root relative position: 3
- root rotation 6D: 6
- joint rotations 6D: 180
- key body positions: 15
- root linear velocity: 3
- root angular velocity: 3

每步总计 `210D`，10 步窗口总计 `2100D`。

这套表示与现有 `smp_agent.py` 的 prior/env 一致性检查兼容，不需要修改 reward 主逻辑。

## Task Design

### Task Definition

新增 `task_velocity` 环境，目标是：

- 跟踪目标平面速度 `v_tar`
- 尽量让角色面向目标速度方向

该任务语义比现有 `task_steering` 更清晰，更适合作为 G1 walking controller 的基础版本。

### Task Observation

任务只向策略暴露局部目标速度：

- `v_tar_local = [v_x, v_y]`

不额外提供目标朝向向量或未来参考状态。

### Task Reward

环境内 task reward 定义为两项加权和：

1. 速度跟踪奖励 `r_vel`
2. 朝向奖励 `r_face`

建议形式：

- `r_vel = exp(-vel_err_scale * ||v_root_world - v_tar_world||^2)`
- `r_face = max(0, dot(d_root_world, d_tar_world))`

当目标速度接近零时，`r_face` 直接设为 1，以避免方向退化。

环境 task reward：

- `r_task = reward_velocity_w * r_vel + reward_face_w * r_face`

训练总奖励继续由 `SMPAgent` 组合：

- `r_total = task_reward_weight * r_task + smp_reward_weight * r_smp`

## Target Sampler

Phase 1 采用保守的“前向优先”速度命令采样，而不是全向 2D locomotion。

环境内部维护世界坐标系下的目标速度 `v_tar_world`，按固定时间间隔重采样：

- `speed ~ U(tar_speed_min, tar_speed_max)`
- `heading_offset ~ U(-tar_heading_range, tar_heading_range)`
- 相对角色初始前进方向生成目标速度

推荐默认参数：

- `tar_speed_min: 0.5`
- `tar_speed_max: 2.0`
- `tar_heading_range: 0.35`
- `tar_change_time_min: 4.0`
- `tar_change_time_max: 7.0`

这样做的原因：

- 早期 G1 locomotion 数据集大概率以前进步态为主。
- 先让任务命令分布落在 prior 支持区域内，更容易训稳。
- 后续可在数据更丰富时扩展到完整平面速度空间。

## Files To Add Or Update

### New Files

- `mimickit/envs/task_velocity_env.py`
- `data/envs/smp_velocity_g1_env.yaml`
- `data/agents/smp_velocity_g1_agent.yaml`
- `args/smp_velocity_g1_args.txt`
- `tools/diffusion_model/config/tinymdm_g1_locomotion.yaml`
- `data/datasets/dataset_g1_locomotion.yaml`

### Updated Files

- `mimickit/envs/env_builder.py`

新增 `env_name: "task_velocity"` 的注册逻辑。

## Config Constraints

为了通过 `SMPAgent._check_prior_env_config()` 的一致性校验，prior config 和 RL env config 必须在以下字段完全一致：

- `global_obs`
- `root_height_obs`
- `enable_tar_obs`
- `num_disc_obs_steps`
- `disc_dof_vel_obs`
- `key_bodies` 数量
- `control_freq`

本阶段统一采用：

- `global_obs: False`
- `root_height_obs: True`
- `enable_tar_obs: False`
- `disc_dof_vel_obs: False`
- `num_disc_obs_steps: 10`
- 5 个 G1 `key_bodies`
- `control_freq: 30`

## Initial Hyperparameters

### Prior

建议从现有 `tinymdm_multi_clip.yaml` 平移：

- `control_freq: 30`
- `num_iterations: 200_000`
- `batch_size: 512`
- `lr: 2e-4`

`motion_file` 指向 `data/datasets/dataset_g1_locomotion.yaml`。

### Policy

从 `data/agents/smp_task_humanoid_agent.yaml` 平移，初始保持：

- `task_reward_weight: 0.5`
- `smp_reward_weight: 0.5`
- `sds_loss_scale: 6`
- `diffusion_steps: [22, 15, 8]`
- `enable_gsi: True`

任务环境参数建议：

- `reward_velocity_w: 0.7`
- `reward_face_w: 0.3`
- `reward_velocity_scale: 0.5`

## Training Pipeline

1. 训练 G1 locomotion prior：

   `python tools/diffusion_model/train_tinymdm.py --cfg_path tools/diffusion_model/config/tinymdm_g1_locomotion.yaml --out_dir output/smp_prior_g1_locomotion`

2. 将 prior 输出写入 `data/agents/smp_velocity_g1_agent.yaml`：

- `smp_prior_cfg: output/smp_prior_g1_locomotion/diffusion_config.yaml`
- `smp_prior_model: output/smp_prior_g1_locomotion/model.pt`

3. 训练 G1 walking policy：

   `python mimickit/run.py --mode train --arg_file args/smp_velocity_g1_args.txt`

4. 测试 G1 walking policy：

   `python mimickit/run.py --mode test --arg_file args/smp_velocity_g1_args.txt --num_envs 4 --visualize true --model_file output/smp_velocity_g1/model.pt`

## Validation

Prior 阶段的验证标准：

- 生成样本应呈现稳定、自然的 G1 locomotion
- 不应出现明显冻结、坍塌或高频抖动

Policy 阶段的验证标准：

- 给定速度命令时，角色能够稳定前进
- 步态应保持与数据集一致的自然风格
- 速度跟踪不应以明显破坏步态为代价

调参优先级：

1. `smp_reward_weight`
2. `task_reward_weight`
3. `reward_velocity_scale`
4. `tar_heading_range`

## Risks

- 若数据集覆盖范围过窄，策略可能学会只在少数速度区间稳定行走。
- 若 target sampler 过宽，策略可能在 prior 不支持的指令区域内崩溃。
- 若 `smp_reward_weight` 太低，策略会更像速度控制器而不是自然步态控制器。
- 若 `smp_reward_weight` 太高，策略可能忽略速度指令。

## Out Of Scope Follow-Up

Phase 2 将单独处理：

- `67D` actor observation
- privileged critic
- domain randomization for deployment
- real robot deployment path
