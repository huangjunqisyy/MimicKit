from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mimickit.util import torch_util


class LafanCsvPlayer:
    def __init__(self, csv_file, device="cpu", quat_order="xyzw", dof_size=29):
        self._csv_file = Path(csv_file)
        self._device = torch.device(device)
        self._quat_order = quat_order.lower()
        self._dof_size = int(dof_size)
        self._frame_index = 0

        self._frames = self._load_frames(self._csv_file)
        self._num_frames = self._frames.shape[0]
        return

    def get_csv_file(self) -> Path:
        return self._csv_file

    def get_frames(self) -> np.ndarray:
        return self._frames.copy()

    def get_num_frames(self) -> int:
        return self._num_frames

    def get_frame_index(self) -> int:
        return self._frame_index

    def set_frame(self, frame_index: int) -> int:
        self._frame_index = int(np.clip(frame_index, 0, self._num_frames - 1))
        return self._frame_index

    def next_frame(self) -> int:
        return self.set_frame(self._frame_index + 1)

    def prev_frame(self) -> int:
        return self.set_frame(self._frame_index - 1)

    def get_current_state(self):
        frame = torch.tensor(self._frames[self._frame_index], device=self._device, dtype=torch.float32)

        root_pos = frame[0:3].unsqueeze(0)
        root_rot = frame[3:7]
        dof_pos = frame[7:].unsqueeze(0)

        if self._quat_order == "wxyz":
            root_rot = root_rot[[1, 2, 3, 0]]
        elif self._quat_order != "xyzw":
            raise ValueError(f"Unsupported quaternion order: {self._quat_order}")

        root_rot = torch_util.quat_normalize(root_rot.unsqueeze(0))
        return root_pos, root_rot, dof_pos

    def _load_frames(self, csv_file: Path) -> np.ndarray:
        frames = np.loadtxt(csv_file, delimiter=",", dtype=np.float32)
        frames = np.atleast_2d(frames)

        expected_cols = 3 + 4 + self._dof_size
        if frames.shape[1] != expected_cols:
            raise ValueError(
                f"Expected {expected_cols} columns in {csv_file}, got {frames.shape[1]}"
            )

        return frames
