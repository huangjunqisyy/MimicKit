import tempfile
import unittest
from pathlib import Path

import yaml

from tools import view_dataset_motion


class ViewDatasetMotionTests(unittest.TestCase):
    def test_format_motion_listing_includes_index_and_weight(self):
        motions = [
            {"file": "data/motions/a.pkl", "weight": 1.0},
            {"file": "data/motions/b.pkl", "weight": 3.5},
        ]

        lines = view_dataset_motion.format_motion_listing(motions)

        self.assertEqual(
            lines,
            [
                "00: data/motions/a.pkl  weight=1.0",
                "01: data/motions/b.pkl  weight=3.5",
            ],
        )

    def test_build_view_env_config_replaces_motion_file_only(self):
        template = {
            "env_name": "view_motion",
            "char_file": "data/assets/humanoid/humanoid.xml",
            "camera_mode": "track",
            "motion_file": "data/datasets/dataset_humanoid_locomotion.yaml",
            "episode_length": 20.0,
        }
        motions = [{"file": "data/motions/humanoid/humanoid_walk.pkl", "weight": 1.0}]

        config = view_dataset_motion.build_view_env_config(template, motions, 0)

        self.assertEqual(config["motion_file"], "data/motions/humanoid/humanoid_walk.pkl")
        self.assertEqual(config["char_file"], template["char_file"])
        self.assertEqual(config["episode_length"], template["episode_length"])

    def test_write_temp_env_config_persists_yaml(self):
        config = {"env_name": "view_motion", "motion_file": "data/motions/a.pkl"}

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = view_dataset_motion.write_temp_env_config(config, Path(tmpdir), "demo")

            self.assertTrue(out_path.exists())
            self.assertEqual(yaml.safe_load(out_path.read_text()), config)


if __name__ == "__main__":
    unittest.main()
