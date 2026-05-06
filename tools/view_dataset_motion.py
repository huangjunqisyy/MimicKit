import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def load_dataset_motions(dataset_path):
    motion_config = yaml.safe_load(Path(dataset_path).read_text())
    motions = motion_config["motions"]
    return motions


def format_motion_listing(motions):
    lines = []
    for idx, motion in enumerate(motions):
        lines.append(f"{idx:02d}: {motion['file']}  weight={motion['weight']}")
    return lines


def load_env_template(env_template_path):
    return yaml.safe_load(Path(env_template_path).read_text())


def build_view_env_config(template_config, motions, motion_index):
    if motion_index < 0 or motion_index >= len(motions):
        raise IndexError(f"Motion index {motion_index} out of range [0, {len(motions) - 1}]")

    config = dict(template_config)
    config["motion_file"] = motions[motion_index]["file"]
    return config


def write_temp_env_config(config, output_dir, name_stem):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{name_stem}.yaml"
    out_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return out_path


def build_run_command(python_executable, engine_config, env_config, num_envs):
    return [
        python_executable,
        "mimickit/run.py",
        "--mode",
        "test",
        "--num_envs",
        str(num_envs),
        "--visualize",
        "true",
        "--engine_config",
        engine_config,
        "--env_config",
        str(env_config),
    ]


def parse_args(argv):
    parser = argparse.ArgumentParser(description="List or view motions from a MimicKit dataset YAML.")
    parser.add_argument("--dataset", required=True, help="Path to dataset YAML, e.g. data/datasets/dataset_humanoid_locomotion.yaml")
    parser.add_argument("--env-template", required=True, help="Path to a view_motion env YAML template for the target character")
    parser.add_argument("--index", type=int, default=None, help="Motion index to visualize. Omit to print the dataset listing.")
    parser.add_argument("--engine-config", default="data/engines/isaac_lab_engine.yaml", help="Engine config to use when launching the viewer")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of envs to launch when visualizing a single motion")
    parser.add_argument("--temp-dir", default="/tmp", help="Directory for the generated temporary env YAML")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dataset_path = Path(args.dataset)
    motions = load_dataset_motions(dataset_path)

    if args.index is None:
        for line in format_motion_listing(motions):
            print(line)
        return 0

    template_config = load_env_template(args.env_template)
    view_config = build_view_env_config(template_config, motions, args.index)
    env_name = f"view_motion_{dataset_path.stem}_{args.index:02d}"
    env_config_path = write_temp_env_config(view_config, args.temp_dir, env_name)

    print(f"Selected motion: {motions[args.index]['file']}")
    print(f"Generated env config: {env_config_path}")

    cmd = build_run_command(
        python_executable=sys.executable,
        engine_config=args.engine_config,
        env_config=env_config_path,
        num_envs=args.num_envs,
    )
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
