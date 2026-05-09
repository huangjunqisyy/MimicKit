"""Generate class-conditional motions from a trained CondDiT prior model.

Usage:
    python tools/diffusion_model/generate_cond_motions.py \
        --cfg_path tools/diffusion_model/config/tinymdm_g1_locomotion_cond.yaml \
        --model_file output/smp_prior_g1_locomotion_cond/model.pt \
        --out_dir output/cond_samples/walk \
        --class_label 0
"""

import sys
sys.path.append("mimickit")

from argparse import ArgumentParser
import numpy as np
import os
import random
import torch
import yaml

import anim.motion as motion
from learning.tinymdm.tinymdm_model import TinyMDMModel
from motion_prior_dataset import MotionPriorData


def fixseed(seed):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def generate_cond_motions(cfg_path, model_file, out_dir, class_label, num_samples=8, seed=0, save_gif=False):
    fixseed(seed)

    with open(cfg_path, "r") as stream:
        config = yaml.safe_load(stream)

    with open(config["env_config"], "r") as stream:
        env_config = yaml.safe_load(stream)

    os.makedirs(out_dir, exist_ok=True)

    dataset_env = MotionPriorData(config)
    obs_space = dataset_env.get_obs_space()
    num_obs_steps = env_config["num_disc_obs_steps"]
    fps = dataset_env.control_freq
    num_frames = obs_space.shape[-1] // int(config.get("input_channel", obs_space.shape[-1] // num_obs_steps))

    config["input_dim"] = obs_space.shape[-1]
    config["input_channel"] = int(config["input_dim"] / num_obs_steps)

    model = TinyMDMModel(config)
    state_dict = torch.load(model_file, map_location=config["device"])
    model.load_state_dict(state_dict)
    model.eval()
    model.to(config["device"])

    gen_func = model.sample_ema if model.model_ema else model.sample

    class_labels = torch.full((num_samples,), class_label, dtype=torch.long, device=config["device"])

    gen_samples = gen_func(
        shape=obs_space.shape,
        batch_size=num_samples,
        device=config["device"],
        sampler="ddpm",
        class_labels=class_labels,
    )
    gen_samples = model.unnormalize(gen_samples.reshape([num_samples, num_frames, -1]))

    label_name = {0: "walk", 1: "run"}.get(class_label, f"class{class_label}")
    print(f"Generating {num_samples} motions for class {class_label} ({label_name})")

    for i, gen_sample in enumerate(gen_samples):
        frames = dataset_env.convert_sample_to_frames(gen_sample).detach().cpu().numpy()
        sample_motion = motion.Motion(loop_mode=motion.LoopMode.CLAMP, fps=fps, frames=frames)

        out_motion_file = os.path.join(out_dir, f"motion_{i:03d}.pkl")
        sample_motion.save(out_motion_file)
        print(f"  Saved: {out_motion_file}")

        if save_gif:
            pos_sample = dataset_env.calc_joint_position_from_frame(frames)[None, ...]
            out_gif_path = os.path.join(out_dir, f"motion_{i:03d}")
            dataset_env.plot_jnt(jnt_pos=pos_sample, out_path=out_gif_path)
            print(f"  GIF: {out_gif_path}.gif")

    print(f"Done. {num_samples} motions saved to {out_dir}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cfg_path", type=str, required=True,
                        help="Path to CondDiT prior config YAML")
    parser.add_argument("--model_file", type=str, required=True,
                        help="Path to trained prior model .pt")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory for .pkl motion files")
    parser.add_argument("--class_label", type=int, default=0,
                        help="Speed class: 0=walk, 1=run")
    parser.add_argument("--num_samples", type=int, default=8,
                        help="Number of motion samples to generate")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed")
    parser.add_argument("--save_gif", action="store_true", default=False,
                        help="Also render each motion as a skeletal GIF animation")
    args = parser.parse_args()

    generate_cond_motions(
        cfg_path=args.cfg_path,
        model_file=args.model_file,
        out_dir=args.out_dir,
        class_label=args.class_label,
        num_samples=args.num_samples,
        seed=args.seed,
        save_gif=args.save_gif,
    )
