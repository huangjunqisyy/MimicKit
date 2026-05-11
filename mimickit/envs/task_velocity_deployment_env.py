import gymnasium.spaces as spaces
import numpy as np
import torch

import envs.task_velocity_env as task_velocity_env
import util.torch_util as torch_util


class TaskVelocityDeploymentEnv(task_velocity_env.TaskVelocityEnv):
    """TaskVelocityEnv variant that produces deployment-compatible observations.

    Replaces the DeepMimic-style actor observation (root state + joint rotations
    + key body positions) with the sensor-style observation expected by the
    unitree_rl_mjlab deploy pipeline:

        base_ang_vel (3) + projected_gravity (3) + velocity_commands (3)
        + joint_pos_rel (29) + joint_vel_rel (29) = 67

    The original disc_obs / SDS reward / GSI logic is inherited from SMPEnv and
    remains unchanged.

    Provides privileged observations for asymmetric actor-critic training:
        root_height (1) + root_vel_obs (3) + key_pos (15) = 19
    """

    def __init__(self, env_config, engine_config, num_envs, device, visualize,
                 record_video=False):
        self._default_joint_pos = torch.tensor(
            env_config["default_joint_pos"], device=device, dtype=torch.float)
        ang_vel_range = env_config.get("tar_ang_vel_z_range", [-1.0, 1.0])
        self._tar_ang_vel_z_min = float(ang_vel_range[0])
        self._tar_ang_vel_z_max = float(ang_vel_range[1])
        self._rel_standing_envs = float(env_config.get("rel_standing_envs", 0.0))
        self._reward_stand_still_w = float(env_config.get("reward_stand_still_w", 0.0))
        self._stand_still_speed_threshold = float(env_config.get("stand_still_speed_threshold", 0.1))

        super().__init__(env_config=env_config, engine_config=engine_config,
                         num_envs=num_envs, device=device, visualize=visualize,
                         record_video=record_video)
        return

    def get_privileged_obs_space(self):
        priv_dim = self._privileged_obs_buf.shape[-1]
        return spaces.Box(low=-np.inf, high=np.inf, shape=[priv_dim],
                          dtype=np.float32)

    def _build_sim_tensors(self, config):
        super()._build_sim_tensors(config)
        num_envs = self.get_num_envs()
        self._tar_ang_vel_z = torch.zeros(
            [num_envs], device=self._device, dtype=torch.float)
        return

    def _build_data_buffers(self):
        # _privileged_obs_buf 必须在 super 之前创建，
        # 因为 super()._build_data_buffers() → get_obs_space() → _compute_obs()
        num_envs = self.get_num_envs()
        priv_dim = 1 + 3 + len(self._key_body_ids) * 3
        self._privileged_obs_buf = torch.zeros(
            [num_envs, priv_dim], device=self._device, dtype=torch.float)

        super()._build_data_buffers()

        # _info dict 在 super 调用中才被创建，所以此处在 super 之后注入
        self._info["privileged_obs"] = self._privileged_obs_buf
        return

    def _compute_obs(self, env_ids=None):
        char_id = self._get_char_id()
        root_pos = self._engine.get_root_pos(char_id)
        root_rot = self._engine.get_root_rot(char_id)
        root_ang_vel = self._engine.get_root_ang_vel(char_id)
        root_vel = self._engine.get_root_vel(char_id)
        dof_pos = self._engine.get_dof_pos(char_id)
        dof_vel = self._engine.get_dof_vel(char_id)
        body_pos = self._engine.get_body_pos(char_id)
        tar_vel = self._tar_vel
        tar_ang_vel_z = self._tar_ang_vel_z

        if env_ids is not None:
            root_pos = root_pos[env_ids]
            root_rot = root_rot[env_ids]
            root_ang_vel = root_ang_vel[env_ids]
            root_vel = root_vel[env_ids]
            dof_pos = dof_pos[env_ids]
            dof_vel = dof_vel[env_ids]
            body_pos = body_pos[env_ids]
            tar_vel = tar_vel[env_ids]
            tar_ang_vel_z = tar_ang_vel_z[env_ids]

        obs = compute_deployment_obs(
            root_rot=root_rot,
            root_ang_vel=root_ang_vel,
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            tar_vel=tar_vel,
            tar_ang_vel_z=tar_ang_vel_z,
            default_joint_pos=self._default_joint_pos,
        )

        key_pos = body_pos[..., self._key_body_ids, :]
        priv_obs = compute_privileged_obs(
            root_pos=root_pos,
            root_rot=root_rot,
            root_vel=root_vel,
            key_pos=key_pos,
        )

        if env_ids is None:
            self._privileged_obs_buf[:] = priv_obs
        else:
            self._privileged_obs_buf[env_ids] = priv_obs

        return obs

    def _update_reward(self):
        super()._update_reward()
        if self._reward_stand_still_w <= 0.0:
            return
        char_id = self._get_char_id()
        dof_pos = self._engine.get_dof_pos(char_id)
        tar_speed = torch.linalg.norm(self._tar_vel, dim=-1)
        stand_still_r = compute_stand_still_reward(
            dof_pos, self._default_joint_pos, tar_speed, self._stand_still_speed_threshold)
        self._reward_buf[:] = self._reward_buf + self._reward_stand_still_w * stand_still_r
        return

    def _reset_task(self, env_ids):
        super()._reset_task(env_ids)
        if len(env_ids) > 0:
            self._reset_tar_ang_vel_z(env_ids)
            self._apply_standing_envs(env_ids)
        return

    def _reset_tar_ang_vel_z(self, env_ids):
        rand = torch.rand(env_ids.shape[0], device=self._device, dtype=torch.float)
        rand = (self._tar_ang_vel_z_max - self._tar_ang_vel_z_min) * rand + self._tar_ang_vel_z_min
        self._tar_ang_vel_z[env_ids] = rand
        return

    def _apply_standing_envs(self, env_ids):
        if self._rel_standing_envs <= 0.0:
            return
        n = env_ids.shape[0]
        n_standing = max(1, int(n * self._rel_standing_envs + 0.5))
        standing_idx = torch.randperm(n, device=self._device)[:n_standing]
        standing_env_ids = env_ids[standing_idx]
        self._tar_vel[standing_env_ids] = 0.0
        self._tar_ang_vel_z[standing_env_ids] = 0.0
        self._tar_speed_buf[standing_env_ids] = 0.0
        return


@torch.jit.script
def compute_deployment_obs(root_rot, root_ang_vel, dof_pos, dof_vel,
                           tar_vel, tar_ang_vel_z, default_joint_pos):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) -> Tensor

    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)

    # base_ang_vel (3): angular velocity in body frame (matching IMU gyro)
    base_ang_vel = torch_util.quat_rotate(torch_util.quat_conjugate(root_rot), root_ang_vel)

    # projected_gravity (3): world gravity [0,0,-1] rotated into body frame
    gravity_world = torch.zeros_like(root_ang_vel)
    gravity_world[..., 2] = -1.0
    gravity_body = torch_util.quat_rotate(torch_util.quat_conjugate(root_rot),
                                          gravity_world)

    # velocity_commands (3): local lin_vel (x,y) + ang_vel (z)
    tar_vel_3d = torch.cat(
        [tar_vel, tar_ang_vel_z.unsqueeze(-1)], dim=-1)
    velocity_commands = torch_util.quat_rotate(heading_inv_rot, tar_vel_3d)

    # joint_pos_rel (29): relative to default pose
    joint_pos_rel = dof_pos - default_joint_pos

    obs = torch.cat([
        base_ang_vel,
        gravity_body,
        velocity_commands,
        joint_pos_rel,
        dof_vel,
    ], dim=-1)
    return obs


@torch.jit.script
def compute_privileged_obs(root_pos, root_rot, root_vel, key_pos):
    # type: (Tensor, Tensor, Tensor, Tensor) -> Tensor
    """Privileged observations for asymmetric actor-critic.

    Returns (in local coordinate frame):
      - root_height (1D)
      - root_vel_obs (3D) — local linear velocity
      - key_pos (N*3) — key body positions relative to root, local frame
    """
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)

    # root_height
    root_height = root_pos[..., 2:3]

    # root linear velocity in local frame
    root_vel_obs = torch_util.quat_rotate(heading_inv_rot, root_vel)

    # key body positions relative to root, in local frame
    root_pos_expand = root_pos.unsqueeze(-2)
    key_pos_rel = key_pos - root_pos_expand  # [B, N_key, 3]
    num_keys = key_pos_rel.shape[1]
    key_pos_rel_flat = key_pos_rel.reshape(-1, 3)  # [B * N_key, 3]
    heading_inv_expand = heading_inv_rot.unsqueeze(-2).repeat(1, num_keys, 1)
    heading_inv_flat = heading_inv_expand.reshape(-1, 4)  # [B * N_key, 4]
    key_pos_local_flat = torch_util.quat_rotate(
        heading_inv_flat, key_pos_rel_flat)  # [B * N_key, 3]
    key_pos_local = key_pos_local_flat.reshape(
        key_pos_rel.shape[0], num_keys * 3)  # [B, N_key * 3]

    obs = torch.cat([root_height, root_vel_obs, key_pos_local], dim=-1)
    return obs


@torch.jit.script
def compute_stand_still_reward(dof_pos, default_joint_pos, tar_speed, speed_threshold):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    """Reward joints staying close to default pose when speed command is small.

    Penalises deviation from default_joint_pos, gated by tar_speed < speed_threshold.
    Returns 1.0 when joints perfectly match default and speed=0, decaying toward 0
    as joints deviate. Not active when speed command exceeds the threshold.
    """
    joint_deviation = torch.sum(torch.abs(dof_pos - default_joint_pos), dim=-1)
    num_joints = float(dof_pos.shape[-1])
    mean_deviation = joint_deviation / num_joints
    stand_still_r = torch.exp(-mean_deviation)
    mask = (tar_speed < speed_threshold).float()
    return stand_still_r * mask
