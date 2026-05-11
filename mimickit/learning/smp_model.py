import gymnasium.spaces as spaces
import numpy as np

import learning.ppo_model as ppo_model
import util.torch_util as torch_util


class SMPModel(ppo_model.PPOModel):
    def __init__(self, config, env):
        self._has_privileged_obs = hasattr(env, "get_privileged_obs_space")
        super().__init__(config, env)
        return

    def _build_critic_input_dict(self, env):
        if not self._has_privileged_obs:
            return super()._build_critic_input_dict(env)

        obs_space = env.get_obs_space()
        priv_space = env.get_privileged_obs_space()
        critic_dim = obs_space.shape[-1] + priv_space.shape[-1]
        return {"obs": spaces.Box(low=-np.inf, high=np.inf, shape=[critic_dim],
                                  dtype=np.float32)}

    def _build_critic(self, config, env):
        super()._build_critic(config, env)
        return

    def eval_critic(self, obs):
        return super().eval_critic(obs)
