from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re

import numpy as np
import yaml

_SEGMENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")
_NON_IDENTIFIER_PATTERN = re.compile(r"[^A-Za-z0-9_]+")


@dataclass(frozen=True)
class Segment:
    name: str
    start_frame: int
    end_frame: int


def validate_segment_name(name: str) -> bool:
    return bool(_SEGMENT_NAME_PATTERN.fullmatch(name))


def sanitize_identifier(name: str, default: str = "segment") -> str:
    sanitized = _NON_IDENTIFIER_PATTERN.sub("_", name).strip("_")
    return sanitized if sanitized else default


def crop_segment_frames(frames: np.ndarray, start_frame: int, end_frame: int) -> np.ndarray:
    assert start_frame <= end_frame
    assert start_frame >= 0
    assert end_frame < len(frames)
    return frames[start_frame : end_frame + 1]


def save_segments(
    frames: np.ndarray,
    segments: list[Segment],
    source_file: str | Path,
    output_root: str | Path,
    fps: int | float,
) -> Path:
    source_path = Path(source_file)
    output_root = Path(output_root)
    result_dir = output_root / sanitize_identifier(source_path.stem, default="source")
    result_dir.mkdir(parents=True, exist_ok=True)

    metadata_segments = []
    for idx, segment in enumerate(segments):
        if not validate_segment_name(segment.name):
            raise ValueError(f"Invalid segment name: {segment.name}")

        crop = crop_segment_frames(frames, segment.start_frame, segment.end_frame)
        crop_filename = f"{idx:03d}_{segment.name}.csv"
        crop_path = result_dir / crop_filename
        np.savetxt(crop_path, crop, delimiter=",", fmt="%.8f")

        segment_meta = asdict(segment)
        segment_meta["file"] = crop_filename
        segment_meta["num_frames"] = int(crop.shape[0])
        metadata_segments.append(segment_meta)

    metadata = {
        "source_file": str(source_path),
        "fps": fps,
        "segments": metadata_segments,
    }
    metadata_path = result_dir / "segments.yaml"
    metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False))
    return result_dir
