"""Batch convert .pkl motion files to skeletal GIF animations.

Usage:
    # Convert all .pkl files in a directory
    python tools/diffusion_model/pkl_to_gif.py \
        --cfg_path tools/diffusion_model/config/tinymdm_g1_locomotion_cond.yaml \
        --pkl_dir output/cond_samples/walk

    # Convert a single file
    python tools/diffusion_model/pkl_to_gif.py \
        --cfg_path tools/diffusion_model/config/tinymdm_g1_locomotion_cond.yaml \
        --pkl_file output/cond_samples/walk/motion_000.pkl
"""

import sys
sys.path.append("mimickit")

from argparse import ArgumentParser
import glob
import os
import yaml

import numpy as np
import pickle as pkl
import torch
from motion_prior_dataset import MotionPriorData


def pkl_to_frames(pkl_path):
    with open(pkl_path, "rb") as f:
        motion_data = pkl.load(f)
    if isinstance(motion_data, dict):
        frames = motion_data["frames"]
    else:
        frames = motion_data.frames
    if not isinstance(frames, torch.Tensor):
        frames = torch.tensor(np.array(frames), dtype=torch.float32)
    return frames


def convert_single(dataset_env, pkl_path, out_path=None):
    frames = pkl_to_frames(pkl_path)
    pos_sample = dataset_env.calc_joint_position_from_frame(frames)[None, ...]
    if out_path is None:
        out_path = os.path.splitext(pkl_path)[0]
    dataset_env.plot_jnt(jnt_pos=pos_sample, out_path=out_path)
    return out_path


def convert_batch(cfg_path, pkl_dir=None, pkl_file=None):
    with open(cfg_path, "r") as stream:
        config = yaml.safe_load(stream)

    dataset_env = MotionPriorData(config)

    if pkl_file is not None:
        pkl_paths = [pkl_file]
    elif pkl_dir is not None:
        pkl_paths = sorted(glob.glob(os.path.join(pkl_dir, "motion_*.pkl")))
    else:
        raise ValueError("Must specify --pkl_dir or --pkl_file")

    if not pkl_paths:
        print(f"No .pkl files found.")
        return

    print(f"Converting {len(pkl_paths)} motion(s) to GIF...")
    for pkl_path in pkl_paths:
        out_path = os.path.splitext(pkl_path)[0]
        convert_single(dataset_env, pkl_path, out_path=out_path)
        print(f"  {os.path.basename(pkl_path)} -> {os.path.basename(out_path)}.gif")

    print(f"Done. {len(pkl_paths)} GIF(s) saved.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cfg_path", type=str, required=True,
                        help="Path to prior config YAML (needed for character model)")
    parser.add_argument("--pkl_dir", type=str, default=None,
                        help="Directory containing motion_*.pkl files")
    parser.add_argument("--pkl_file", type=str, default=None,
                        help="Single .pkl file to convert")
    args = parser.parse_args()

    convert_batch(
        cfg_path=args.cfg_path,
        pkl_dir=args.pkl_dir,
        pkl_file=args.pkl_file,
    )
