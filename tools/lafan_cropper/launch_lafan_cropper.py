import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from tools.lafan_cropper.lafan_crop_io import sanitize_identifier


def load_env_template(env_template_path):
    return yaml.safe_load(Path(env_template_path).read_text())


def build_crop_env_config(template_config, csv_file, output_dir, csv_fps, quat_order):
    config = dict(template_config)
    config["csv_file"] = str(Path(csv_file).resolve())
    config["output_dir"] = str(Path(output_dir).resolve())
    config["csv_fps"] = int(csv_fps)
    config["quat_order"] = quat_order
    return config


def write_temp_env_config(config, temp_dir, name_stem):
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_path = temp_dir / f"{name_stem}.yaml"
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
        str(engine_config),
        "--env_config",
        str(env_config),
    ]


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Launch the IsaacLab LaFAN CSV cropper for G1.")
    parser.add_argument("--csv-file", required=True, help="Path to one retargeted LaFAN CSV file")
    parser.add_argument(
        "--env-template",
        default="data/envs/view_motion_g1_lafan_crop_env.yaml",
        help="Template env YAML for the cropper",
    )
    parser.add_argument(
        "--engine-config",
        default="data/engines/isaac_lab_engine.yaml",
        help="Engine config to use",
    )
    parser.add_argument("--output-dir", default="output/lafan_crops", help="Directory to save cropped CSV segments")
    parser.add_argument("--csv-fps", type=int, default=30, help="Playback FPS for the raw CSV")
    parser.add_argument("--quat-order", default="xyzw", choices=["xyzw", "wxyz"], help="Quaternion order in the CSV")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of envs to launch")
    parser.add_argument("--temp-dir", default=None, help="Directory for the generated temporary env YAML")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    repo_root = Path(__file__).resolve().parents[2]

    template_config = load_env_template(repo_root / args.env_template)
    env_config = build_crop_env_config(
        template_config=template_config,
        csv_file=args.csv_file,
        output_dir=repo_root / args.output_dir,
        csv_fps=args.csv_fps,
        quat_order=args.quat_order,
    )

    temp_dir = Path(args.temp_dir) if args.temp_dir is not None else Path(tempfile.gettempdir())
    env_config_path = write_temp_env_config(
        config=env_config,
        temp_dir=temp_dir,
        name_stem="lafan_crop_{}".format(
            sanitize_identifier(Path(args.csv_file).stem, default="source")
        ),
    )

    cmd = build_run_command(
        python_executable=sys.executable,
        engine_config=repo_root / args.engine_config,
        env_config=env_config_path,
        num_envs=args.num_envs,
    )

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = str(repo_root) + os.pathsep + child_env.get("PYTHONPATH", "")
    subprocess.run(cmd, check=True, cwd=repo_root, env=child_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
