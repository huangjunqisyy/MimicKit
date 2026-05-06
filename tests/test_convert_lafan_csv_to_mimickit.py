import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from mimickit.anim import motion
from tools.lafan_cropper import convert_lafan_csv_to_mimickit as converter


class ConvertLafanCsvToMimicKitTests(unittest.TestCase):
    def test_convert_frames_replaces_root_quat_with_exp_map(self):
        frames = np.array(
            [
                [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0] + [0.25] * 29,
                [4.0, 5.0, 6.0, 0.0, 0.0, 0.70710677, 0.70710677] + [0.5] * 29,
            ],
            dtype=np.float32,
        )

        motion_frames = converter.convert_lafan_csv_frames_to_motion_frames(frames, quat_order="xyzw")

        self.assertEqual(motion_frames.shape, (2, 35))
        np.testing.assert_allclose(motion_frames[0, 0:3], [1.0, 2.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(motion_frames[0, 3:6], [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(motion_frames[1, 3:6], [0.0, 0.0, np.pi / 2.0], atol=1e-5)
        np.testing.assert_allclose(motion_frames[:, 6:], frames[:, 7:], atol=1e-6)

    def test_convert_csv_directory_writes_pkls_and_updates_dataset(self):
        csv_a = np.array([[0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0] + [0.0] * 29], dtype=np.float32)
        csv_b = np.array([[1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0] + [1.0] * 29], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_dir = root / "csv"
            output_dir = root / "motions" / "lafan"
            dataset_file = root / "dataset.yaml"
            input_dir.mkdir(parents=True, exist_ok=True)

            np.savetxt(input_dir / "walk 01.csv", csv_a, delimiter=",", fmt="%.8f")
            np.savetxt(input_dir / "run-02.csv", csv_b, delimiter=",", fmt="%.8f")
            dataset_file.write_text(
                yaml.safe_dump(
                    {"motions": [{"file": "data/motions/g1/g1_walk.pkl", "weight": 1.0}]},
                    sort_keys=False,
                )
            )

            out_files = converter.convert_csv_directory(
                input_dir=input_dir,
                output_dir=output_dir,
                fps=30,
                quat_order="xyzw",
            )
            converter.update_dataset_file(
                dataset_file=dataset_file,
                new_motion_files=out_files,
                weight=1.0,
                repo_root=root,
            )

            self.assertEqual([path.name for path in out_files], ["run_02.pkl", "walk_01.pkl"])
            self.assertTrue((output_dir / "run_02.pkl").exists())
            self.assertTrue((output_dir / "walk_01.pkl").exists())

            walk_motion = motion.load_motion(output_dir / "walk_01.pkl")
            self.assertEqual(walk_motion.fps, 30)
            self.assertEqual(walk_motion.loop_mode, motion.LoopMode.CLAMP)
            np.testing.assert_allclose(walk_motion.frames[0, 0:3], [0.0, 0.0, 0.8], atol=1e-6)
            np.testing.assert_allclose(walk_motion.frames[0, 3:6], [0.0, 0.0, 0.0], atol=1e-6)

            dataset_cfg = yaml.safe_load(dataset_file.read_text())
            self.assertEqual(
                dataset_cfg["motions"],
                [
                    {"file": "data/motions/g1/g1_walk.pkl", "weight": 1.0},
                    {"file": "motions/lafan/run_02.pkl", "weight": 1.0},
                    {"file": "motions/lafan/walk_01.pkl", "weight": 1.0},
                ],
            )


if __name__ == "__main__":
    unittest.main()
