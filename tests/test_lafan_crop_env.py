import unittest

import envs.sim_env as sim_env
from envs.lafan_crop_env import LafanCropEnv


class _StubPlayer:
    def __init__(self, frame_index):
        self._frame_index = frame_index

    def get_frame_index(self):
        return self._frame_index


class LafanCropEnvTests(unittest.TestCase):
    def test_mark_segment_start_does_not_pause_playback(self):
        env = LafanCropEnv.__new__(LafanCropEnv)
        env._play_mode = sim_env.PlayMode.PLAY
        env._player = _StubPlayer(frame_index=156)
        env._active_start_frame = None

        env._mark_segment_start()

        self.assertEqual(env._active_start_frame, 156)
        self.assertEqual(env._play_mode, sim_env.PlayMode.PLAY)


if __name__ == "__main__":
    unittest.main()
