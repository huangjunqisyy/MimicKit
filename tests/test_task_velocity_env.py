import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from envs import task_velocity_env
from envs import env_builder


class TaskVelocityEnvMathTests(unittest.TestCase):
    def test_compute_velocity_observations_returns_local_target_velocity(self):
        root_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        tar_vel = torch.tensor([[1.25, -0.5]], dtype=torch.float32)

        obs = task_velocity_env.compute_velocity_observations(root_rot, tar_vel)

        self.assertTrue(torch.allclose(obs, tar_vel))

    def test_compute_velocity_reward_is_one_for_perfect_tracking_and_facing(self):
        root_pos = torch.tensor([[0.0, 0.0, 0.8]], dtype=torch.float32)
        prev_root_pos = torch.tensor([[-1.0 / 30.0, 0.0, 0.8]], dtype=torch.float32)
        root_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        tar_vel = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

        reward = task_velocity_env.compute_velocity_reward(
            root_pos=root_pos,
            prev_root_pos=prev_root_pos,
            root_rot=root_rot,
            tar_vel=tar_vel,
            dt=1.0 / 30.0,
            vel_err_scale=0.5,
            vel_reward_w=0.7,
            face_reward_w=0.3,
        )

        self.assertTrue(torch.allclose(reward, torch.ones_like(reward)))

    def test_compute_velocity_reward_drops_when_velocity_points_wrong_way(self):
        root_pos = torch.tensor([[0.0, 0.0, 0.8]], dtype=torch.float32)
        prev_root_pos = torch.tensor([[1.0 / 30.0, 0.0, 0.8]], dtype=torch.float32)
        root_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        tar_vel = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

        reward = task_velocity_env.compute_velocity_reward(
            root_pos=root_pos,
            prev_root_pos=prev_root_pos,
            root_rot=root_rot,
            tar_vel=tar_vel,
            dt=1.0 / 30.0,
            vel_err_scale=0.5,
            vel_reward_w=0.7,
            face_reward_w=0.3,
        )

        self.assertLess(reward.item(), 0.5)


class EnvBuilderTaskVelocityTests(unittest.TestCase):
    def test_build_env_dispatches_task_velocity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / "env.yaml"
            engine_path = Path(tmpdir) / "engine.yaml"

            env_path.write_text(yaml.safe_dump({"env_name": "task_velocity"}))
            engine_path.write_text(yaml.safe_dump({"engine_name": "isaac_gym"}))

            fake_env = object()
            with mock.patch("envs.task_velocity_env.TaskVelocityEnv", return_value=fake_env):
                built = env_builder.build_env(str(env_path), str(engine_path), 1, "cpu", False)

            self.assertIs(built, fake_env)


if __name__ == "__main__":
    unittest.main()
