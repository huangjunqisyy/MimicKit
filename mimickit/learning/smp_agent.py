import os
import numpy as np
import torch
import yaml

import envs.base_env as base_env
import learning.rl_util as rl_util
import learning.smp_model as smp_model
import learning.diff_normalizer as diff_normalizer
import learning.normalizer as normalizer
import learning.ppo_agent as ppo_agent
import util.mp_util as mp_util
import util.numeric_guard as numeric_guard
import util.torch_util as torch_util

from learning.tinymdm.tinymdm_model import TinyMDMModel

class SMPAgent(ppo_agent.PPOAgent):
    def __init__(self, config, env, device):
        super().__init__(config, env, device)

        if self._enable_gsi:
            self._check_gsi_env_compatibility()
            self._init_gsi_buffer()
        return
    
    def _load_params(self, config):
        super()._load_params(config)

        self._sds_loss_scale = config["sds_loss_scale"]
        self._smp_reward_scale = config.get("smp_reward_scale", 1.0)
        self._smp_eval_batch_size = config["smp_eval_batch_size"]
        self._diffusion_steps = config.get("diffusion_steps", None)
        self._sds_normalizer_samples = config.get("sds_normalizer_samples", np.inf)

        self._enable_gsi = config.get("enable_gsi", False)
        self._gsi_iters = config.get("gsi_iters", 50)
        self._gsi_sampler = config.get("gsi_sampler", "ddpm")
        self._gsi_inference_steps = config.get("gsi_inference_steps", 10)
        self._gsi_buffer_size = config.get("gsi_buffer_size", 4096)
        self._gsi_regen_num_motions = config.get("gsi_regen_num_motions", 1024)
        self._gsi_batch_size = config.get("gsi_batch_size", 256)
        assert(self._gsi_buffer_size >= self._gsi_regen_num_motions)
        assert(self._gsi_regen_num_motions >= self._gsi_batch_size)
        
        self._task_reward_weight = config["task_reward_weight"]
        self._smp_reward_weight = config["smp_reward_weight"]

        self._use_cond_dit = config.get("use_cond_dit", False)
        self._tar_speed_walk_threshold = config.get("tar_speed_walk_threshold", 1.5)
        return

    def _build_model(self, config):
        model_config = config["model"]
        self._model = smp_model.SMPModel(model_config, self._env)
        self._build_prior_model(config)
        return
    
    def _build_prior_model(self, agent_config):
        smp_cfg_path = agent_config["smp_prior_cfg"]
        model_path = agent_config["smp_prior_model"]
        assert os.path.isfile(smp_cfg_path), "Missing SMP prior config: {}".format(smp_cfg_path)
        assert os.path.isfile(model_path), "Missing SMP prior model: {}".format(model_path)

        with open(smp_cfg_path, "r") as stream:
            config = yaml.safe_load(stream)
        
        self._check_prior_env_config(config)
        
        disc_obs_space = self._env.get_disc_obs_space()

        config["input_dim"] = disc_obs_space.shape[-1]
        self._prior_model = TinyMDMModel(config)

        prior_state_dict = torch.load(model_path, map_location=self._device)
        incompatible_keys = self._prior_model.load_state_dict(prior_state_dict)
        if (len(incompatible_keys[0]) > 0 or len(incompatible_keys[1]) > 0):
            print("loading prior model with incompatible_keys:", incompatible_keys)

        print(
            "Loaded SMP prior model:",
            f"cfg={smp_cfg_path},",
            f"model={model_path}"
        )

        self._prior_model.eval()
        self._prior_model.to(self._device)

        for p in self._prior_model.parameters():
            p.requires_grad = False

        if self._use_cond_dit:
            prior_arch = config.get("arch_name", "DiT")
            assert prior_arch == "CondDiT", \
                "use_cond_dit=True but prior config has arch_name={}, expected CondDiT".format(prior_arch)

        return

    def _check_prior_env_config(self, prior_config):
        with open(prior_config["env_config"], "r") as stream:
            prior_env_config = yaml.safe_load(stream)
       
        env_checks = [
            ("global_obs", self._env._global_obs, False),
            ("root_height_obs", self._env._root_height_obs, False),
            ("enable_tar_obs", self._env._enable_tar_obs, False),
            ("num_disc_obs_steps", self._env._num_disc_obs_steps, None),
            ("disc_dof_vel_obs", self._env._disc_dof_vel_obs, False),
        ]

        for key, env_val, default_val in env_checks:
            prior_val = prior_env_config.get(key, default_val)
            assert prior_val == env_val, \
                "SMP prior env mismatch for {}: prior={}, env={}".format(key, prior_val, env_val)

        prior_key_bodies = prior_env_config.get("key_bodies", [])
        env_num_key_bodies = len(self._env._key_body_ids)
        assert len(prior_key_bodies) == env_num_key_bodies, \
            "SMP prior env mismatch for key_bodies: prior={}, env={}".format(len(prior_key_bodies), env_num_key_bodies)

        prior_control_freq = prior_config.get("control_freq", None)
        env_control_freq = int(round(1.0 / self._env._engine.get_timestep()))
        assert prior_control_freq == env_control_freq, \
            "SMP prior config mismatch for control_freq: prior={}, env={}".format(prior_control_freq, env_control_freq)
        return

    def _build_normalizers(self):
        super()._build_normalizers()
        self._sds_normalizer = diff_normalizer.DiffNormalizer([len(self._diffusion_steps)], device=self._device, dtype=torch.float32)

        if hasattr(self._env, "get_privileged_obs_space"):
            priv_space = self._env.get_privileged_obs_space()
            priv_shape = list(priv_space.shape)
            self._priv_obs_norm = normalizer.Normalizer(priv_shape, device=self._device,
                                                        dtype=torch.float32)
            self._has_privileged_obs = True
        else:
            self._has_privileged_obs = False
        return

    def _train_iter(self):
        info = super()._train_iter()

        if (self._need_sds_normalizer_update()):
            self._update_sds_normalizers()

        if self._need_gsi_update():
            self._update_gsi_buffer()
        
        return info
    
    def _record_data_pre_step(self, obs, info, action, action_info):
        super()._record_data_pre_step(obs, info, action, action_info)

        if self._has_privileged_obs and "privileged_obs" in info:
            priv_obs = info["privileged_obs"]
            self._exp_buffer.record("privileged_obs", priv_obs)
            if self._need_normalizer_update():
                self._priv_obs_norm.record(priv_obs)
        return

    def _record_data_post_step(self, next_obs, r, done, next_info):
        super()._record_data_post_step(next_obs, r, done, next_info)

        disc_obs = next_info["disc_obs"]
        self._exp_buffer.record("disc_obs", disc_obs)

        if self._use_cond_dit:
            tar_speed = next_info["tar_speed"]
            self._exp_buffer.record("tar_speed", tar_speed)

        if self._has_privileged_obs and "privileged_obs" in next_info:
            self._exp_buffer.record("next_privileged_obs",
                                    next_info["privileged_obs"])
        return

    def _need_sds_normalizer_update(self):
        return self._sample_count < self._sds_normalizer_samples

    def _check_gsi_env_compatibility(self):
        assert hasattr(self._env, "init_gsi_buffer"), \
            "GSI init-state buffer only supports SMP envs with init_gsi_buffer()."
        assert not getattr(self._env, "_enable_tar_obs", False), \
            "SMP GSI init-state buffer requires enable_tar_obs=False."
        assert not getattr(self._env, "_pose_termination", False), \
            "SMP GSI init-state buffer requires pose_termination=False."
        return
    
    def _need_gsi_update(self):
        return self._enable_gsi and (self._iter % self._gsi_iters == 0)

    def _update_sds_normalizers(self):
        self._sds_normalizer.update()
        return

    def _build_train_data(self):
        reward_info = self._compute_rewards()

        self.eval()

        obs = self._exp_buffer.get_data("obs")
        next_obs = self._exp_buffer.get_data("next_obs")
        r = self._exp_buffer.get_data("reward")
        done = self._exp_buffer.get_data("done")
        rand_action_mask = self._exp_buffer.get_data("rand_action_mask")
        numeric_guard.assert_finite_tensor("train/reward", r)

        norm_obs = self._obs_norm.normalize(obs)
        norm_next_obs = self._obs_norm.normalize(next_obs)

        if self._has_privileged_obs:
            priv_obs = self._exp_buffer.get_data("privileged_obs")
            next_priv_obs = self._exp_buffer.get_data("next_privileged_obs")
            norm_priv_obs = self._priv_obs_norm.normalize(priv_obs)
            norm_next_priv_obs = self._priv_obs_norm.normalize(next_priv_obs)
            critic_obs = torch.cat([norm_obs, norm_priv_obs], dim=-1)
            next_critic_obs = torch.cat([norm_next_obs, norm_next_priv_obs],
                                        dim=-1)
        else:
            critic_obs = norm_obs
            next_critic_obs = norm_next_obs

        next_critic_inputs = {"obs": next_critic_obs}
        next_vals = torch_util.eval_minibatch(
            self._model.eval_critic, next_critic_inputs,
            self._critic_eval_batch_size)
        next_vals = next_vals.squeeze(-1).detach()
        numeric_guard.assert_finite_tensor("train/next_vals", next_vals)

        succ_val = self._compute_succ_val()
        succ_mask = (done == base_env.DoneFlags.SUCC.value)
        next_vals[succ_mask] = succ_val

        fail_val = self._compute_fail_val()
        fail_mask = (done == base_env.DoneFlags.FAIL.value)
        next_vals[fail_mask] = fail_val

        new_vals = rl_util.compute_td_lambda_return(
            r, next_vals, done, self._discount, self._td_lambda)
        numeric_guard.assert_finite_tensor("train/tar_val", new_vals)

        critic_inputs = {"obs": critic_obs}
        vals = torch_util.eval_minibatch(
            self._model.eval_critic, critic_inputs,
            self._critic_eval_batch_size)
        vals = vals.squeeze(-1).detach()
        numeric_guard.assert_finite_tensor("train/critic_vals", vals)
        adv = new_vals - vals
        numeric_guard.assert_finite_tensor("train/adv", adv)

        rand_action_mask = (rand_action_mask == 1.0).flatten()
        adv_flat = adv.flatten()
        rand_action_adv = adv_flat[rand_action_mask]
        adv_mean, adv_std = mp_util.calc_mean_std(rand_action_adv)
        norm_adv = (adv - adv_mean) / torch.clamp_min(adv_std, 1e-5)
        norm_adv = torch.clamp(norm_adv, -self._norm_adv_clip, self._norm_adv_clip)
        numeric_guard.assert_finite_tensor("train/norm_adv", norm_adv)

        self._exp_buffer.set_data("tar_val", new_vals)
        self._exp_buffer.set_data("adv", norm_adv)

        info = {
            "adv_mean": adv_mean,
            "adv_std": adv_std,
        }
        info = {**info, **reward_info}
        return info

    def _compute_critic_loss(self, batch):
        norm_obs = self._obs_norm.normalize(batch["obs"])
        tar_val = batch["tar_val"]

        if self._has_privileged_obs:
            norm_priv = self._priv_obs_norm.normalize(batch["privileged_obs"])
            critic_obs = torch.cat([norm_obs, norm_priv], dim=-1)
        else:
            critic_obs = norm_obs

        pred = self._model.eval_critic(critic_obs)
        pred = pred.squeeze(-1)
        numeric_guard.assert_finite_tensor("critic/pred", pred)

        diff = tar_val - pred
        loss = torch.mean(torch.square(diff))
        numeric_guard.assert_finite_tensor("critic/loss", loss.reshape(1))

        info = {
            "critic_loss": loss
        }
        return info

    def _compute_rewards(self):
        task_r = self._exp_buffer.get_data_flat("reward")
        disc_obs = self._exp_buffer.get_data_flat("disc_obs")
        numeric_guard.assert_finite_tensor("smp/task_reward", task_r)
        numeric_guard.assert_finite_tensor("smp/disc_obs", disc_obs)

        batch_size = disc_obs.shape[0]
        disc_obs_reshaped = disc_obs.reshape(batch_size, self._env._num_disc_obs_steps, -1)
        norm_disc_obs = self._prior_model.normalize(disc_obs_reshaped)
        norm_disc_obs_flat = norm_disc_obs.reshape(batch_size, -1)
        numeric_guard.assert_finite_tensor("smp/norm_disc_obs", norm_disc_obs_flat)
        smp_r, sds_info = self._calc_smp_rewards(norm_disc_obs_flat)
        
        smp_reward_std, smp_reward_mean = torch.std_mean(smp_r)

        r = self._task_reward_weight * task_r + self._smp_reward_weight * smp_r
        numeric_guard.assert_finite_tensor("smp/combined_reward", r)
        self._exp_buffer.set_data_flat("reward", r)

        info = {
            "smp_reward_mean": smp_reward_mean,
            "smp_reward_std": smp_reward_std
        }
        info.update(sds_info)

        return info

    def _calc_smp_rewards(self, norm_disc_obs):
        n = norm_disc_obs.shape[0]

        smp_r_list = []
        mean_sds_loss_list = []

        if self._use_cond_dit:
            tar_speed = self._exp_buffer.get_data_flat("tar_speed")
            class_labels = (tar_speed >= self._tar_speed_walk_threshold).long()

        with torch.no_grad():
            for i in range(0, n, self._smp_eval_batch_size):
                kwargs = {}
                if self._use_cond_dit:
                    kwargs["class_labels"] = class_labels[i:i+self._smp_eval_batch_size]

                sds_losses = self._prior_model.ESM_SDS_loss(
                    norm_x_obs=norm_disc_obs[i:i+self._smp_eval_batch_size],
                    t_lst=self._diffusion_steps,
                    **kwargs,
                )
                if (not torch.isfinite(sds_losses).all()):
                    bad_rows = numeric_guard.nonfinite_row_indices(sds_losses)
                    global_rows = i + bad_rows
                    num_envs = self.get_num_envs()
                    env_ids = torch.remainder(global_rows, num_envs)
                    step_ids = torch.div(global_rows, num_envs, rounding_mode="floor")
                    row_stats = numeric_guard.format_row_stats(sds_losses, bad_rows)
                    obs_stats = numeric_guard.format_row_stats(norm_disc_obs[i:i+self._smp_eval_batch_size], bad_rows)

                    raise ValueError(
                        "smp/sds_losses contains non-finite values: chunk_start={}, "
                        "env_ids={}, rollout_steps={}, {}, norm_disc_obs={}".format(
                            i,
                            env_ids[:4].tolist(),
                            step_ids[:4].tolist(),
                            row_stats,
                            obs_stats,
                        )
                    )

                if (self._need_sds_normalizer_update()):
                    self._sds_normalizer.record(sds_losses) # shape: (#timesteps)

                sds_losses_norm = self._sds_normalizer.normalize(sds_losses) # (mini_bsz, #timesteps)
                mean_sds_loss_norm = torch.mean(sds_losses_norm, dim=-1)  # (mini_bsz)
                numeric_guard.assert_finite_tensor("smp/sds_losses_norm", sds_losses_norm)
                numeric_guard.assert_finite_tensor("smp/mean_sds_loss_norm", mean_sds_loss_norm)

                smp_r = torch.exp(-mean_sds_loss_norm * self._sds_loss_scale)
                smp_r = smp_r * self._smp_reward_scale
                numeric_guard.assert_finite_tensor("smp/reward", smp_r)

                mean_sds_loss = torch.mean(sds_losses, dim=-1)
                mean_sds_loss_list.append(mean_sds_loss)
                smp_r_list.append(smp_r)

            smp_r = torch.cat(smp_r_list, dim=0)
            mean_sds_loss = torch.cat(mean_sds_loss_list, dim=0)

            sds_info = dict()
            sds_info["sds_loss_mean"] = torch.mean(mean_sds_loss)
            sds_info["sds_loss_std"] = torch.std(mean_sds_loss)
        
        return smp_r, sds_info

    def _init_gsi_buffer(self):
        gsi_samples = self._generate_init_states(self._gsi_buffer_size)
        self._env.init_gsi_buffer(gsi_samples)
        return
    
    def _update_gsi_buffer(self):
        gsi_samples = self._generate_init_states(self._gsi_regen_num_motions)
        self._env.add_gsi_samples(gsi_samples)
        return

    @torch.no_grad()
    def _generate_init_states(self, num_motions):
        disc_obs_space = self._env.get_disc_obs_space()
        num_steps = self._env._num_disc_obs_steps
        batch_size = self._gsi_batch_size

        if self._prior_model.model_ema:
            gen_func = self._prior_model.sample_ema
        else:
            gen_func = self._prior_model.sample

        gsi_samples = []

        if self._use_cond_dit:
            # Generate equal mix of walk (class 0) and run (class 1) init states
            class_splits = [(num_motions // 2, 0), (num_motions - num_motions // 2, 1)]
        else:
            class_splits = [(num_motions, None)]

        for class_count, class_id in class_splits:
            for j in range(0, class_count, batch_size):
                curr_batch_size = min(batch_size, class_count - j)
                kwargs = {}
                if class_id is not None:
                    kwargs["class_labels"] = torch.full(
                        (curr_batch_size,), class_id, dtype=torch.long, device=self._device)
                norm_samples = gen_func(
                    shape=disc_obs_space.shape,
                    batch_size=curr_batch_size,
                    device=self._device,
                    sampler=self._gsi_sampler,
                    num_inference_steps=self._gsi_inference_steps,
                    **kwargs,
                )
                norm_samples = norm_samples.reshape(curr_batch_size, num_steps, -1)
                numeric_guard.assert_finite_tensor("gsi/norm_samples", norm_samples)
                curr_samples = self._prior_model.unnormalize(norm_samples)
                numeric_guard.assert_finite_tensor("gsi/samples", curr_samples)
                gsi_samples.append(curr_samples)

        gsi_samples = torch.cat(gsi_samples, dim=0)
        numeric_guard.assert_finite_tensor("gsi/all_samples", gsi_samples)
        return gsi_samples
