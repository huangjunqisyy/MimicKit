import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools.lafan_cropper.lafan_csv_player import LafanCsvPlayer


class LafanCsvPlayerTests(unittest.TestCase):
    def test_player_clamps_frame_navigation_and_parses_state(self):
        frames = np.array(
            [
                [0, 0, 1, 0, 0, 0, 1] + [0] * 29,
                [1, 2, 3, 0, 0, 0, 1] + [1] * 29,
                [4, 5, 6, 0, 0, 0, 1] + [2] * 29,
            ],
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            np.savetxt(csv_path, frames, delimiter=",", fmt="%.6f")

            player = LafanCsvPlayer(csv_file=csv_path, device="cpu", quat_order="xyzw")

            self.assertEqual(player.get_num_frames(), 3)
            self.assertEqual(player.get_frame_index(), 0)

            player.prev_frame()
            self.assertEqual(player.get_frame_index(), 0)

            player.next_frame()
            player.next_frame()
            player.next_frame()
            self.assertEqual(player.get_frame_index(), 2)

            root_pos, root_rot, dof_pos = player.get_current_state()
            self.assertTrue(torch.equal(root_pos, torch.tensor([[4.0, 5.0, 6.0]])))
            self.assertEqual(tuple(root_rot.shape), (1, 4))
            self.assertEqual(tuple(dof_pos.shape), (1, 29))


if __name__ == "__main__":
    unittest.main()
