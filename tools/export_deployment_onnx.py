#!/usr/bin/env python3
"""将 MimicKit SMP 训练产物导出为 unitree_rl_mjlab deploy 可用的 ONNX 格式。

用法:
  python tools/export_deployment_onnx.py \\
    --agent_cfg data/agents/smp_velocity_g1_deployment_agent.yaml \\
    --env_cfg data/envs/smp_velocity_g1_deployment_env.yaml \\
    --robot_params data/robots/g1_deploy_params.yaml \\
    --checkpoint output/smp_velocity_g1_deployment_01/model.pt \\
    --output_dir deploy/robots/g1/config/policy/velocity/v1

输出:
  deploy/robots/g1/config/policy/velocity/v1/
  ├── exported/
  │   └── policy.onnx
  └── params/
      └── deploy.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, "mimickit")

import onnx
import torch
import yaml


# ---------------------------------------------------------------------------
# ONNX model
# ---------------------------------------------------------------------------

def build_onnx_model(agent, device):
    obs_norm = agent._obs_norm
    a_norm = agent._a_norm
    actor_layers = agent._model._actor_layers
    action_dist = agent._model._action_dist

    class DeploymentPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.obs_norm = obs_norm
            self.a_norm = a_norm
            self.actor_layers = actor_layers
            self.action_dist = action_dist

        def forward(self, obs):
            norm_obs = self.obs_norm.normalize(obs)
            h = self.actor_layers(norm_obs)
            a_dist = self.action_dist(h)
            return self.a_norm.unnormalize(a_dist.mode)

    model = DeploymentPolicy()
    model.to(device)
    model.eval()
    return model


def get_dummy_input(env, device):
    obs_space = env.get_obs_space()
    obs_dim = obs_space.shape[-1]
    return torch.zeros(1, obs_dim, device=device)


def export_onnx(model, dummy_input, onnx_path):
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=18,
        verbose=False,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={},
        dynamo=False,
    )
    print(f"ONNX exported to {onnx_path}")


# ---------------------------------------------------------------------------
# Agent loading
# ---------------------------------------------------------------------------

def _resolve_engine_cfg(engine_cfg_path, checkpoint_path):
    if engine_cfg_path:
        return engine_cfg_path
    # 从 checkpoint 同级目录找 engine_config.yaml
    ckpt_dir = os.path.dirname(checkpoint_path)
    candidate = os.path.join(ckpt_dir, "engine_config.yaml")
    if os.path.isfile(candidate):
        return candidate
    # 从 checkpoint 上级目录找 engine_config.yaml
    parent_dir = os.path.dirname(ckpt_dir)
    candidate = os.path.join(parent_dir, "engine_config.yaml")
    if os.path.isfile(candidate):
        return candidate
    return ""


def load_agent(agent_cfg_path, env_cfg_path, engine_cfg_path, checkpoint_path,
               device):
    from envs.env_builder import build_env
    from learning.smp_agent import SMPAgent

    with open(agent_cfg_path, "r") as f:
        agent_cfg = yaml.safe_load(f)

    engine_file = _resolve_engine_cfg(engine_cfg_path, checkpoint_path)
    env = build_env(env_file=env_cfg_path, engine_file=engine_file,
                    num_envs=1, device=device, visualize=False,
                    record_video=False)

    agent = SMPAgent(config=agent_cfg, env=env, device=device)
    agent.load(checkpoint_path)
    agent.eval()
    return agent, env


# ---------------------------------------------------------------------------
# deploy.yaml generation
# ---------------------------------------------------------------------------

def generate_deploy_yaml(env, robot_params, output_dir):
    params_dir = os.path.join(output_dir, "params")
    os.makedirs(params_dir, exist_ok=True)

    num_joints = len(env._default_joint_pos)
    default_joint_pos = [round(float(x), 4)
                         for x in env._default_joint_pos.cpu().tolist()]

    stiffness = [round(float(x), 4) for x in robot_params["stiffness"]]
    damping = [round(float(x), 4) for x in robot_params["damping"]]
    action_scale = [round(float(x), 6) for x in robot_params["action_scale"]]

    deploy = {
        "joint_ids_map": list(range(num_joints)),
        "step_dt": round(float(env._engine.get_timestep()), 4),
        "stiffness": stiffness,
        "damping": damping,
        "default_joint_pos": default_joint_pos,
        "commands": {
            "base_velocity": {
                "ranges": {
                    "lin_vel_x": [float(env._tar_speed_min),
                                  float(env._tar_speed_max)],
                    "lin_vel_y": [-0.5, 0.5],
                    "ang_vel_z": [env._tar_ang_vel_z_min,
                                  env._tar_ang_vel_z_max],
                    "heading": None,
                }
            }
        },
        "actions": {
            "JointPositionAction": {
                "clip": None,
                "joint_names": [".*"],
                "scale": [1.0] * num_joints,
                "offset": [0.0] * num_joints,
                "joint_ids": None,
            }
        },
        "observations": {
            "base_ang_vel": {
                "params": {},
                "clip": None,
                "scale": [1.0, 1.0, 1.0],
                "history_length": 1,
            },
            "projected_gravity": {
                "params": {},
                "clip": None,
                "scale": [1.0, 1.0, 1.0],
                "history_length": 1,
            },
            "velocity_commands": {
                "params": {"command_name": "base_velocity"},
                "clip": None,
                "scale": [1.0, 1.0, 1.0],
                "history_length": 1,
            },
            "joint_pos_rel": {
                "params": {},
                "clip": None,
                "scale": [1.0] * num_joints,
                "history_length": 1,
            },
            "joint_vel_rel": {
                "params": {},
                "clip": None,
                "scale": [1.0] * num_joints,
                "history_length": 1,
            },
        },
    }

    deploy_path = os.path.join(params_dir, "deploy.yaml")
    with open(deploy_path, "w") as f:
        yaml.dump(deploy, f, default_flow_style=False, allow_unicode=True,
                  sort_keys=False)
    print(f"deploy.yaml written to {deploy_path}")
    return deploy


# ---------------------------------------------------------------------------
# ONNX metadata
# ---------------------------------------------------------------------------

def build_onnx_metadata(env, robot_params):
    joint_names = robot_params["joint_names"]
    num_joints = len(env._default_joint_pos)

    def _csv(arr, decimals=3):
        fmt = f"{{:.{decimals}f}}"
        return ",".join(fmt.format(float(x)) for x in arr)

    return {
        "joint_names": ",".join(joint_names),
        "joint_stiffness": _csv(robot_params["stiffness"]),
        "joint_damping": _csv(robot_params["damping"]),
        "default_joint_pos": _csv(env._default_joint_pos.cpu().tolist()),
        "action_scale": _csv(robot_params["action_scale"]),
        "observation_names": (
            "base_ang_vel,projected_gravity,velocity_commands,"
            "joint_pos_rel,joint_vel_rel"
        ),
    }


def attach_onnx_metadata(onnx_path, metadata):
    model = onnx.load(onnx_path)
    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = str(v)
        model.metadata_props.append(entry)
    onnx.save(model, onnx_path)
    print(f"Metadata attached to {onnx_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Export MimicKit SMP model to deployment-ready ONNX")
    parser.add_argument("--agent_cfg", required=True,
                        help="Agent config YAML path")
    parser.add_argument("--env_cfg", required=True,
                        help="Deployment env config YAML path")
    parser.add_argument("--engine_cfg", default=None,
                        help="Engine config path (optional)")
    parser.add_argument("--robot_params", required=True,
                        help="Robot deploy params YAML "
                        "(e.g. data/robots/g1_deploy_params.yaml)")
    parser.add_argument("--checkpoint", required=True,
                        help="Trained model checkpoint .pt path")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for deploy artifacts")
    parser.add_argument("--device", default="cpu",
                        help="Device to use (cpu/cuda)")
    args = parser.parse_args()

    # Load robot params
    with open(args.robot_params, "r") as f:
        robot_params = yaml.safe_load(f)

    device = args.device

    print("Loading agent and environment...")
    agent, env = load_agent(
        agent_cfg_path=args.agent_cfg,
        env_cfg_path=args.env_cfg,
        engine_cfg_path=args.engine_cfg or "",
        checkpoint_path=args.checkpoint,
        device=device,
    )

    print("Building ONNX model...")
    onnx_model = build_onnx_model(agent, device)
    dummy_input = get_dummy_input(env, device)

    exported_dir = os.path.join(args.output_dir, "exported")
    onnx_path = os.path.join(exported_dir, "policy.onnx")

    export_onnx(onnx_model, dummy_input, onnx_path)

    with torch.no_grad():
        test_out = onnx_model(dummy_input)
    print(f"Input shape: {dummy_input.shape}, Output shape: {test_out.shape}")

    print("Generating deploy.yaml...")
    generate_deploy_yaml(env, robot_params, args.output_dir)

    metadata = build_onnx_metadata(env, robot_params)
    attach_onnx_metadata(onnx_path, metadata)

    print(f"\nDone! Output: {args.output_dir}")
    print(f"  {onnx_path}")
    print(f"  {os.path.join(args.output_dir, 'params', 'deploy.yaml')}")


if __name__ == "__main__":
    main()
