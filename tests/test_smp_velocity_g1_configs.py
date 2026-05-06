import unittest
from pathlib import Path

import yaml


class SMPVelocityG1ConfigTests(unittest.TestCase):
    def test_prior_and_env_configs_match_on_required_smp_fields(self):
        env_cfg = yaml.safe_load(Path("data/envs/smp_velocity_g1_env.yaml").read_text())
        prior_cfg = yaml.safe_load(Path("tools/diffusion_model/config/tinymdm_g1_locomotion.yaml").read_text())
        prior_env_cfg = yaml.safe_load(Path(prior_cfg["env_config"]).read_text())

        keys = [
            "global_obs",
            "root_height_obs",
            "enable_tar_obs",
            "num_disc_obs_steps",
            "disc_dof_vel_obs",
        ]

        for key in keys:
            self.assertEqual(env_cfg[key], prior_env_cfg[key])

        self.assertEqual(len(env_cfg["key_bodies"]), len(prior_env_cfg["key_bodies"]))
        self.assertEqual(prior_cfg["control_freq"], 30)

    def test_agent_config_points_to_g1_prior_output_paths(self):
        agent_cfg = yaml.safe_load(Path("data/agents/smp_velocity_g1_agent.yaml").read_text())

        self.assertEqual(agent_cfg["agent_name"], "SMP")
        self.assertEqual(agent_cfg["smp_prior_cfg"], "output/smp_prior_g1_locomotion/diffusion_config.yaml")
        self.assertEqual(agent_cfg["smp_prior_model"], "output/smp_prior_g1_locomotion/model.pt")

    def test_arg_file_points_to_new_g1_velocity_configs(self):
        arg_text = Path("args/smp_velocity_g1_args.txt").read_text()

        self.assertIn("--engine_config data/engines/isaac_lab_engine.yaml", arg_text)
        self.assertIn("--env_config data/envs/smp_velocity_g1_env.yaml", arg_text)
        self.assertIn("--agent_config data/agents/smp_velocity_g1_agent.yaml", arg_text)

    def test_dataset_contains_at_least_one_motion(self):
        dataset_cfg = yaml.safe_load(Path("data/datasets/dataset_g1_locomotion.yaml").read_text())

        self.assertGreaterEqual(len(dataset_cfg["motions"]), 1)


if __name__ == "__main__":
    unittest.main()
