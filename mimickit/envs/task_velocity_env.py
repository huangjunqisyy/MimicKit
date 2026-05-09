import torch

import envs.smp_env as smp_env
import util.torch_util as torch_util


class TaskVelocityEnv(smp_env.SMPEnv):
    def __init__(self, env_config, engine_config, num_envs, device, visualize, record_video=False):
        self._tar_speed_min = float(env_config["tar_speed_min"])
        self._tar_speed_max = float(env_config["tar_speed_max"])
        self._tar_heading_range = float(env_config["tar_heading_range"])
        self._tar_change_time_min = float(env_config["tar_change_time_min"])
        self._tar_change_time_max = float(env_config["tar_change_time_max"])

        self._reward_velocity_w = float(env_config["reward_velocity_w"])
        self._reward_face_w = float(env_config["reward_face_w"])
        self._reward_velocity_scale = float(env_config["reward_velocity_scale"])

        super().__init__(env_config=env_config, engine_config=engine_config,
                         num_envs=num_envs, device=device, visualize=visualize,
                         record_video=record_video)
        return

    def _build_sim_tensors(self, config):
        super()._build_sim_tensors(config)

        num_envs = self.get_num_envs()
        self._tar_vel = torch.zeros([num_envs, 2], device=self._device, dtype=torch.float)
        self._tar_change_times = torch.zeros([num_envs], device=self._device, dtype=torch.float)
        self._prev_root_pos = torch.zeros([num_envs, 3], device=self._device, dtype=torch.float)
        return

    def _build_data_buffers(self):
        super()._build_data_buffers()
        self._tar_speed_buf = torch.zeros(self.get_num_envs(), device=self._device, dtype=torch.float)
        self._info["tar_speed"] = self._tar_speed_buf
        return

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self._record_char_root()
        return

    def _record_char_root(self):
        char_id = self._get_char_id()
        root_pos = self._engine.get_root_pos(char_id)
        self._prev_root_pos[:] = root_pos
        return

    def _update_task(self):
        reset_task_mask = self._time_buf >= self._tar_change_times
        reset_env_ids = reset_task_mask.nonzero(as_tuple=False).flatten()

        if (len(reset_env_ids) > 0):
            self._reset_task(reset_env_ids)
        return

    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)

        if (len(env_ids) > 0):
            self._reset_task(env_ids)
        return

    def _reset_task(self, env_ids):
        self._reset_tar_vel(env_ids)

        rand_dt = torch.rand(env_ids.shape[0], device=self._device, dtype=torch.float)
        rand_dt = (self._tar_change_time_max - self._tar_change_time_min) * rand_dt + self._tar_change_time_min
        self._tar_change_times[env_ids] = self._time_buf[env_ids] + rand_dt

        self._tar_speed_buf[env_ids] = torch.linalg.norm(self._tar_vel[env_ids], dim=-1)
        return

    def _reset_tar_vel(self, env_ids):
        char_id = self._get_char_id()
        root_rot = self._engine.get_root_rot(char_id)[env_ids]

        heading_rot = torch_util.calc_heading_quat(root_rot)
        facing_dir = torch.zeros([env_ids.shape[0], 3], device=self._device, dtype=root_rot.dtype)
        facing_dir[..., 0] = 1.0
        facing_dir = torch_util.quat_rotate(heading_rot, facing_dir)
        facing_theta = torch.atan2(facing_dir[..., 1], facing_dir[..., 0])

        rand_speed = torch.rand(env_ids.shape[0], device=self._device, dtype=torch.float)
        rand_speed = (self._tar_speed_max - self._tar_speed_min) * rand_speed + self._tar_speed_min

        rand_heading = 2.0 * torch.rand(env_ids.shape[0], device=self._device, dtype=torch.float) - 1.0
        rand_heading = facing_theta + self._tar_heading_range * rand_heading

        tar_vel = torch.stack([torch.cos(rand_heading), torch.sin(rand_heading)], dim=-1)
        tar_vel = rand_speed.unsqueeze(-1) * tar_vel
        self._tar_vel[env_ids] = tar_vel
        return

    def _compute_obs(self, env_ids=None):
        obs = super()._compute_obs(env_ids)

        char_id = self._get_char_id()
        root_rot = self._engine.get_root_rot(char_id)
        tar_vel = self._tar_vel

        if (env_ids is not None):
            root_rot = root_rot[env_ids]
            tar_vel = tar_vel[env_ids]

        task_obs = compute_velocity_observations(root_rot, tar_vel)
        obs = torch.cat([obs, task_obs], dim=-1)
        return obs

    def _update_reward(self):
        char_id = self._get_char_id()
        char_root_pos = self._engine.get_root_pos(char_id)
        char_root_rot = self._engine.get_root_rot(char_id)

        self._reward_buf[:] = compute_velocity_reward(
            root_pos=char_root_pos,
            prev_root_pos=self._prev_root_pos,
            root_rot=char_root_rot,
            tar_vel=self._tar_vel,
            dt=self._engine.get_timestep(),
            vel_err_scale=self._reward_velocity_scale,
            vel_reward_w=self._reward_velocity_w,
            face_reward_w=self._reward_face_w,
        )
        return

    def _update_misc(self):
        super()._update_misc()
        self._update_task()
        return


@torch.jit.script
def compute_velocity_observations(root_rot, tar_vel):
    # type: (Tensor, Tensor) -> Tensor
    tar_vel_3d = torch.cat([tar_vel, torch.zeros_like(tar_vel[..., 0:1])], dim=-1)
    heading_rot = torch_util.calc_heading_quat_inv(root_rot)
    local_tar_vel = torch_util.quat_rotate(heading_rot, tar_vel_3d)
    return local_tar_vel[..., 0:2]


@torch.jit.script
def compute_velocity_reward(root_pos, prev_root_pos, root_rot, tar_vel, dt,
                            vel_err_scale, vel_reward_w, face_reward_w):
    # type: (Tensor, Tensor, Tensor, Tensor, float, float, float, float) -> Tensor
    delta_root_pos = root_pos - prev_root_pos
    root_vel = delta_root_pos[..., 0:2] / dt
    vel_err = tar_vel - root_vel
    vel_reward = torch.exp(-vel_err_scale * torch.sum(torch.square(vel_err), dim=-1))

    heading_rot = torch_util.calc_heading_quat(root_rot)
    facing_dir = torch.zeros_like(root_pos)
    facing_dir[..., 0] = 1.0
    facing_dir = torch_util.quat_rotate(heading_rot, facing_dir)[..., 0:2]

    tar_speed = torch.linalg.norm(tar_vel, dim=-1)
    face_reward = torch.ones_like(tar_speed)

    moving_mask = tar_speed > 1e-5
    if torch.any(moving_mask):
        tar_dir = torch.zeros_like(tar_vel[moving_mask])
        tar_dir = tar_vel[moving_mask] / tar_speed[moving_mask].unsqueeze(-1)
        face_err = torch.sum(facing_dir[moving_mask] * tar_dir, dim=-1)
        face_reward[moving_mask] = torch.clamp_min(face_err, 0.0)

    reward = vel_reward_w * vel_reward + face_reward_w * face_reward
    return reward
