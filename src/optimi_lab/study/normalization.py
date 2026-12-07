"""A normalization frame pinned in a JSON file the first time its key is read, so a report never rescales a run.

The frames are :func:`optimi_lab.metric.pinned_frames`; this module only stores them. The file is replaced
atomically, so a reader never sees a half-written frame. Delete the file to re-pin deliberately.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from optimi_lab.metric import pinned_frames

__all__ = ['pinned_normalization']


def pinned_normalization(path: Path, points: Mapping[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each key's ``(ideal, nadir)``, PINNED in the JSON file *path* the first time the key is read."""
    stored = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    pinned = {
        key: (np.array(frame['lower'], dtype=float), np.array(frame['upper'], dtype=float))
        for key, frame in stored.items()
    }
    frames = pinned_frames(pinned, points)
    if frames.keys() != pinned.keys():
        record = {key: {'lower': lo.tolist(), 'upper': hi.tolist()} for key, (lo, hi) in frames.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        staged.write_text(json.dumps(record, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        staged.replace(path)
    return frames
