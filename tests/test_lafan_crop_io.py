import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from tools.lafan_cropper import lafan_crop_io


class LafanCropIOTests(unittest.TestCase):
    def test_validate_segment_name_allows_only_ascii_word_chars(self):
        self.assertTrue(lafan_crop_io.validate_segment_name("walk_forward_01"))
        self.assertTrue(lafan_crop_io.validate_segment_name("A1"))
        self.assertFalse(lafan_crop_io.validate_segment_name("walk forward"))
        self.assertFalse(lafan_crop_io.validate_segment_name("侧向"))
        self.assertFalse(lafan_crop_io.validate_segment_name("kick-1"))

    def test_crop_segment_frames_is_inclusive(self):
        frames = np.arange(30, dtype=np.float32).reshape(10, 3)

        cropped = lafan_crop_io.crop_segment_frames(frames, 2, 5)

        np.testing.assert_array_equal(cropped, frames[2:6])

    def test_sanitize_identifier_rewrites_non_ascii_word_chars(self):
        self.assertEqual(lafan_crop_io.sanitize_identifier("walk 01"), "walk_01")
        self.assertEqual(lafan_crop_io.sanitize_identifier("kick-01"), "kick_01")
        self.assertEqual(lafan_crop_io.sanitize_identifier("侧向", default="source"), "source")

    def test_save_segments_writes_csvs_and_yaml(self):
        frames = np.arange(72, dtype=np.float32).reshape(12, 6)
        segments = [
            lafan_crop_io.Segment(name="walk", start_frame=1, end_frame=3),
            lafan_crop_io.Segment(name="run", start_frame=5, end_frame=8),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            result_dir = lafan_crop_io.save_segments(
                frames=frames,
                segments=segments,
                source_file="/data/src/walk-1 subject1.csv",
                output_root=out_dir,
                fps=30,
            )

            self.assertEqual(result_dir, out_dir / "walk_1_subject1")
            self.assertTrue((result_dir / "000_walk.csv").exists())
            self.assertTrue((result_dir / "001_run.csv").exists())
            self.assertTrue((result_dir / "segments.yaml").exists())

            walk = np.loadtxt(result_dir / "000_walk.csv", delimiter=",", dtype=np.float32)
            run = np.loadtxt(result_dir / "001_run.csv", delimiter=",", dtype=np.float32)
            np.testing.assert_array_equal(walk, frames[1:4])
            np.testing.assert_array_equal(run, frames[5:9])

            meta = yaml.safe_load((result_dir / "segments.yaml").read_text())
            self.assertEqual(meta["source_file"], "/data/src/walk-1 subject1.csv")
            self.assertEqual(meta["fps"], 30)
            self.assertEqual(len(meta["segments"]), 2)
            self.assertEqual(meta["segments"][0]["name"], "walk")
            self.assertEqual(meta["segments"][0]["start_frame"], 1)
            self.assertEqual(meta["segments"][0]["end_frame"], 3)


if __name__ == "__main__":
    unittest.main()
