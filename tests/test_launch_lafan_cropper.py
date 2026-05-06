import tempfile
import unittest
from pathlib import Path

import yaml

from tools.lafan_cropper import launch_lafan_cropper


class LaunchLafanCropperTests(unittest.TestCase):
    def test_build_crop_env_config_sets_runtime_fields(self):
        template = {
            "env_name": "lafan_crop",
            "char_file": "data/assets/g1/g1.xml",
            "csv_file": "",
            "output_dir": "output/lafan_crops",
            "csv_fps": 30,
            "quat_order": "xyzw",
        }

        config = launch_lafan_cropper.build_crop_env_config(
            template_config=template,
            csv_file="/data/sample.csv",
            output_dir="/tmp/crops",
            csv_fps=60,
            quat_order="wxyz",
        )

        self.assertEqual(config["csv_file"], str(Path("/data/sample.csv").resolve()))
        self.assertEqual(config["output_dir"], str(Path("/tmp/crops").resolve()))
        self.assertEqual(config["csv_fps"], 60)
        self.assertEqual(config["quat_order"], "wxyz")
        self.assertEqual(config["char_file"], template["char_file"])

    def test_write_temp_env_config_persists_yaml(self):
        config = {"env_name": "lafan_crop", "csv_file": "/data/sample.csv"}

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = launch_lafan_cropper.write_temp_env_config(config, tmpdir, "lafan_crop_demo")
            self.assertTrue(out_path.exists())
            self.assertEqual(yaml.safe_load(out_path.read_text()), config)

    def test_sanitized_temp_name_uses_ascii_word_chars(self):
        stem = launch_lafan_cropper.sanitize_identifier("dance-1 subject1", default="source")
        self.assertEqual(stem, "dance_1_subject1")


if __name__ == "__main__":
    unittest.main()
