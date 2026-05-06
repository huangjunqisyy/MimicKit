from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import yaml

from mimickit.anim import motion
from mimickit.util import torch_util
from tools.lafan_cropper.lafan_crop_io import sanitize_identifier


def load_lafan_csv_frames(csv_file: str | Path, dof_size: int = 29) -> np.ndarray:
    csv_path = Path(csv_file)
    frames = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    frames = np.atleast_2d(frames)

    expected_cols = 3 + 4 + dof_size
    if frames.shape[1] != expected_cols:
        raise ValueError(
            f"Expected {expected_cols} columns in {csv_path}, got {frames.shape[1]}"
        )

    return frames


def convert_lafan_csv_frames_to_motion_frames(
    frames: np.ndarray,
    quat_order: str = "xyzw",
) -> np.ndarray:
    quat_order = quat_order.lower()
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"Unsupported quaternion order: {quat_order}")

    root_pos = np.asarray(frames[:, 0:3], dtype=np.float32)
    root_quat = np.asarray(frames[:, 3:7], dtype=np.float32)
    dof_pos = np.asarray(frames[:, 7:], dtype=np.float32)

    root_quat = torch.tensor(root_quat, dtype=torch.float32)
    if quat_order == "wxyz":
        root_quat = root_quat[:, [1, 2, 3, 0]]

    root_quat = torch_util.quat_normalize(root_quat)
    root_exp_map = torch_util.quat_to_exp_map(root_quat).cpu().numpy().astype(np.float32)

    motion_frames = np.concatenate([root_pos, root_exp_map, dof_pos], axis=-1)
    return motion_frames


def build_output_motion_path(csv_file: str | Path, output_dir: str | Path) -> Path:
    csv_path = Path(csv_file)
    output_dir = Path(output_dir)
    stem = sanitize_identifier(csv_path.stem, default="motion")
    return output_dir / f"{stem}.pkl"


def convert_csv_file(
    csv_file: str | Path,
    output_file: str | Path,
    fps: int = 30,
    quat_order: str = "xyzw",
    loop_mode: str = "CLAMP",
) -> Path:
    csv_file = Path(csv_file)
    output_file = Path(output_file)

    frames = load_lafan_csv_frames(csv_file)
    motion_frames = convert_lafan_csv_frames_to_motion_frames(frames, quat_order=quat_order)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    out_motion = motion.Motion(
        loop_mode=motion.LoopMode[loop_mode.upper()],
        fps=int(fps),
        frames=motion_frames,
    )
    out_motion.save(output_file)
    return output_file


def convert_csv_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    fps: int = 30,
    quat_order: str = "xyzw",
    loop_mode: str = "CLAMP",
) -> list[Path]:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    csv_files = sorted(input_dir.glob("*.csv"))
    if len(csv_files) == 0:
        raise ValueError(f"No CSV files found in {input_dir}")

    output_files = []
    for csv_file in csv_files:
        output_file = build_output_motion_path(csv_file, output_dir)
        convert_csv_file(
            csv_file=csv_file,
            output_file=output_file,
            fps=fps,
            quat_order=quat_order,
            loop_mode=loop_mode,
        )
        output_files.append(output_file)

    return output_files


def build_motion_entries(
    motion_files: Iterable[str | Path],
    weight: float = 1.0,
    repo_root: str | Path | None = None,
) -> list[dict]:
    repo_root_path = Path(repo_root).resolve() if repo_root is not None else None
    entries = []

    for motion_file in motion_files:
        motion_path = Path(motion_file).resolve()
        if repo_root_path is not None:
            try:
                file_str = motion_path.relative_to(repo_root_path).as_posix()
            except ValueError:
                file_str = motion_path.as_posix()
        else:
            file_str = motion_path.as_posix()

        entries.append({"file": file_str, "weight": float(weight)})

    return entries


def merge_motion_entries(existing_entries: list[dict], new_entries: list[dict]) -> list[dict]:
    merged = list(existing_entries)
    existing_files = {entry["file"] for entry in existing_entries}

    for entry in new_entries:
        if entry["file"] not in existing_files:
            merged.append(entry)
            existing_files.add(entry["file"])

    return merged


def update_dataset_file(
    dataset_file: str | Path,
    new_motion_files: Iterable[str | Path],
    weight: float = 1.0,
    repo_root: str | Path | None = None,
) -> Path:
    dataset_path = Path(dataset_file)

    if dataset_path.exists():
        dataset_cfg = yaml.safe_load(dataset_path.read_text()) or {}
    else:
        dataset_cfg = {}

    existing_entries = dataset_cfg.get("motions", [])
    new_entries = build_motion_entries(new_motion_files, weight=weight, repo_root=repo_root)
    dataset_cfg["motions"] = merge_motion_entries(existing_entries, new_entries)

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(yaml.safe_dump(dataset_cfg, sort_keys=False))
    return dataset_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Convert retargeted LaFAN CSV clips into MimicKit motion PKLs.")
    parser.add_argument("--input-dir", default="data/motions/g1/g1lafancsv", help="Directory containing input CSV clips")
    parser.add_argument("--output-dir", default="data/motions/g1/lafan", help="Directory to write output PKL clips")
    parser.add_argument("--dataset-file", default="data/datasets/dataset_g1_locomotion.yaml", help="Dataset YAML to append converted clips to")
    parser.add_argument("--fps", type=int, default=30, help="FPS for the output motion clips")
    parser.add_argument("--quat-order", default="xyzw", choices=["xyzw", "wxyz"], help="Quaternion order used by the CSV root rotation")
    parser.add_argument("--loop-mode", default="CLAMP", choices=["CLAMP", "WRAP"], help="Loop mode for the output motion files")
    parser.add_argument("--weight", type=float, default=1.0, help="Dataset weight assigned to each converted clip")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]

    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = repo_root / input_dir

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir

    dataset_file = Path(args.dataset_file)
    if not dataset_file.is_absolute():
        dataset_file = repo_root / dataset_file

    output_files = convert_csv_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        fps=args.fps,
        quat_order=args.quat_order,
        loop_mode=args.loop_mode,
    )

    update_dataset_file(
        dataset_file=dataset_file,
        new_motion_files=output_files,
        weight=args.weight,
        repo_root=repo_root,
    )

    print(f"Converted {len(output_files)} clips to {output_dir}")
    print(f"Updated dataset file: {dataset_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
