import numpy as np
import torch

import engines.engine as engine
import envs.base_env as base_env
import envs.char_env as char_env
import envs.sim_env as sim_env
from tools.lafan_cropper.lafan_crop_io import Segment, save_segments, validate_segment_name
from tools.lafan_cropper.lafan_csv_player import LafanCsvPlayer
from util.logger import Logger


class LafanCropEnv(char_env.CharEnv):
    def __init__(self, env_config, engine_config, num_envs, device, visualize):
        self._csv_file = env_config["csv_file"]
        self._csv_fps = env_config.get("csv_fps", 30)
        self._quat_order = env_config.get("quat_order", "xyzw")
        self._output_dir = env_config.get("output_dir", "output/lafan_crops")

        self._player = None
        self._segments = []
        self._active_start_frame = None
        self._quit_requested = False

        engine_config["sim_freq"] = engine_config["control_freq"]
        super().__init__(
            env_config=env_config,
            engine_config=engine_config,
            num_envs=num_envs,
            device=device,
            visualize=visualize,
        )

        if self._visualize:
            self._play_mode = sim_env.PlayMode.PAUSE

        self._sync_current_frame()
        return

    def _build_envs(self, env_config, num_envs):
        super()._build_envs(env_config, num_envs)
        self._player = LafanCsvPlayer(
            csv_file=self._csv_file,
            device=self._device,
            quat_order=self._quat_order,
            dof_size=self._kin_char_model.get_dof_size(),
        )
        return

    def _build_character(self, env_id, env_config, color=None):
        char_file = env_config["char_file"]
        char_id = self._engine.create_obj(
            env_id=env_id,
            obj_type=engine.ObjType.articulated,
            asset_file=char_file,
            name="character",
            start_pos=self._init_root_pos.cpu().numpy(),
            start_rot=self._init_root_rot.cpu().numpy(),
            enable_self_collisions=False,
            disable_motors=True,
            color=color,
        )
        return char_id

    def _build_sim_tensors(self, env_config):
        super()._build_sim_tensors(env_config)
        if self._has_key_bodies():
            char_id = self._get_char_id()
            body_pos = self._engine.get_body_pos(char_id)
            self._ref_body_pos = torch.zeros_like(body_pos)
        return

    def _setup_gui(self):
        super()._setup_gui()

        self._engine.register_keyboard_callback("Z", self._mark_segment_start)
        self._engine.register_keyboard_callback("X", self._mark_segment_end)
        self._engine.register_keyboard_callback("B", self._step_frame_backward)
        self._engine.register_keyboard_callback("U", self._undo_last_segment)
        self._engine.register_keyboard_callback("C", self._clear_pending_start)
        self._engine.register_keyboard_callback("S", self._save_segments)
        self._engine.register_keyboard_callback("Q", self._request_quit)

        Logger.print("LaFAN crop hotkeys:")
        Logger.print("  ENTER play_pause")
        Logger.print("  SPACE step_forward")
        Logger.print("  B prev_frame")
        Logger.print("  Z mark_start")
        Logger.print("  X mark_end_and_name")
        Logger.print("  U undo_last_segment")
        Logger.print("  C clear_start")
        Logger.print("  S save_segments")
        Logger.print("  Q quit")
        return

    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)
        if len(env_ids) > 0:
            self._player.set_frame(0)
            self._segments = []
            self._active_start_frame = None
            self._sync_current_frame()
        return

    def _apply_action(self, actions):
        if self._quit_requested:
            raise SystemExit(0)

        if self._play_mode == sim_env.PlayMode.PLAY:
            self._player.next_frame()
        elif self._play_mode == sim_env.PlayMode.ONE_STEP:
            self._player.next_frame()

        self._sync_current_frame()

        if self._player.get_frame_index() >= self._player.get_num_frames() - 1:
            self._play_mode = sim_env.PlayMode.PAUSE
        return

    def _update_reward(self):
        self._reward_buf[:] = 0.0
        return

    def _update_done(self):
        self._done_buf[:] = base_env.DoneFlags.NULL.value
        return

    def _update_misc(self):
        if self._quit_requested:
            raise SystemExit(0)
        return

    def _render(self):
        while True:
            if self._quit_requested:
                raise SystemExit(0)

            self._update_camera()
            self._render_scene()

            if self._play_mode != sim_env.PlayMode.PAUSE:
                break

        if self._play_mode == sim_env.PlayMode.ONE_STEP:
            self._player.next_frame()
            self._sync_current_frame()
            self._play_mode = sim_env.PlayMode.PAUSE
        return

    def _render_scene(self):
        super()._render_scene()
        self._render_key_points()
        return

    def _sync_current_frame(self):
        root_pos, root_rot, dof_pos = self._player.get_current_state()
        joint_rot = self._kin_char_model.dof_to_rot(dof_pos)
        body_pos, body_rot = self._kin_char_model.forward_kinematics(root_pos, root_rot, joint_rot)

        char_id = self._get_char_id()
        self._engine.set_root_pos(None, char_id, root_pos)
        self._engine.set_root_rot(None, char_id, root_rot)
        self._engine.set_root_vel(None, char_id, 0.0)
        self._engine.set_root_ang_vel(None, char_id, 0.0)
        self._engine.set_dof_pos(None, char_id, dof_pos)
        self._engine.set_dof_vel(None, char_id, 0.0)
        self._engine.set_body_pos(None, char_id, body_pos)
        self._engine.set_body_rot(None, char_id, body_rot)
        self._engine.set_body_vel(None, char_id, 0.0)
        self._engine.set_body_ang_vel(None, char_id, 0.0)

        if self._has_key_bodies():
            self._ref_body_pos[:] = body_pos
        return

    def _step_frame_backward(self):
        self._play_mode = sim_env.PlayMode.PAUSE
        self._player.prev_frame()
        self._sync_current_frame()
        Logger.print("Frame {}".format(self._player.get_frame_index()))
        return

    def _mark_segment_start(self):
        self._active_start_frame = self._player.get_frame_index()
        Logger.print("Segment start set to frame {}".format(self._active_start_frame))
        return

    def _mark_segment_end(self):
        self._play_mode = sim_env.PlayMode.PAUSE
        if self._active_start_frame is None:
            Logger.print("No active segment start. Press Z first.")
            return

        end_frame = self._player.get_frame_index()
        start_frame = min(self._active_start_frame, end_frame)
        end_frame = max(self._active_start_frame, end_frame)
        segment_name = self._prompt_segment_name()

        segment = Segment(name=segment_name, start_frame=start_frame, end_frame=end_frame)
        self._segments.append(segment)
        self._active_start_frame = None

        Logger.print(
            "Added segment {} [{}:{}]".format(segment.name, segment.start_frame, segment.end_frame)
        )
        return

    def _undo_last_segment(self):
        self._play_mode = sim_env.PlayMode.PAUSE
        if len(self._segments) == 0:
            Logger.print("No saved segments to undo.")
            return

        segment = self._segments.pop()
        Logger.print("Removed segment {}".format(segment.name))
        return

    def _clear_pending_start(self):
        self._play_mode = sim_env.PlayMode.PAUSE
        self._active_start_frame = None
        Logger.print("Cleared active segment start.")
        return

    def _save_segments(self):
        self._play_mode = sim_env.PlayMode.PAUSE
        if len(self._segments) == 0:
            Logger.print("No segments to save.")
            return

        result_dir = save_segments(
            frames=self._player.get_frames(),
            segments=self._segments,
            source_file=self._csv_file,
            output_root=self._output_dir,
            fps=self._csv_fps,
        )
        Logger.print("Saved {} segments to {}".format(len(self._segments), result_dir))
        return

    def _request_quit(self):
        self._quit_requested = True
        self._play_mode = sim_env.PlayMode.PLAY
        Logger.print("Quit requested.")
        return

    def _prompt_segment_name(self):
        existing_names = {segment.name for segment in self._segments}

        while True:
            default_name = self._build_default_segment_name(existing_names)
            user_input = input(
                "Segment name [A-Za-z0-9_], blank for {}: ".format(default_name)
            ).strip()
            segment_name = user_input if user_input else default_name

            if not validate_segment_name(segment_name):
                Logger.print("Invalid name. Use only English letters, digits, or underscore.")
                continue
            if segment_name in existing_names:
                Logger.print("Name already exists. Choose a unique name.")
                continue
            return segment_name

    def _build_default_segment_name(self, existing_names):
        idx = 0
        while True:
            name = "segment_{:03d}".format(idx)
            if name not in existing_names:
                return name
            idx += 1

    def _render_key_points(self):
        if self._has_key_bodies():
            line_width = 2.0
            num_key_bodies = self._key_body_ids.shape[0]
            cols = np.array(3 * num_key_bodies * [[1.0, 0.0, 0.0, 1.0]], dtype=np.float32)

            for env_id in range(self.get_num_envs()):
                key_body_pos = self._ref_body_pos[env_id][self._key_body_ids]
                key_body_pos = key_body_pos.cpu().numpy()

                start_verts = 0.2 * np.array(
                    [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                    dtype=np.float32,
                )
                end_verts = 0.2 * np.array(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                )

                key_body_pos = np.expand_dims(key_body_pos, -2)
                start_verts = key_body_pos + np.expand_dims(start_verts, 0)
                end_verts = key_body_pos + np.expand_dims(end_verts, 0)

                self._engine.draw_lines(
                    env_id,
                    start_verts.reshape([-1, 3]),
                    end_verts.reshape([-1, 3]),
                    cols,
                    line_width,
                )
        return
