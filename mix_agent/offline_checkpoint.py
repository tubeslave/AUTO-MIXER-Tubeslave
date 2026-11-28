"""Atomic, replayable checkpoints for the offline iterative mix optimizer."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import soundfile as sf


def convert_numpy_types(value: Any) -> Any:
    """Convert nested NumPy values into JSON-safe Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): convert_numpy_types(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [convert_numpy_types(item) for item in value]
    return value


class OfflineCheckpointStore:
    """Persist state metadata and a full-mix preview without copying source stems.

    The accepted corrections are deterministic and replayable, so checkpoints
    store their ordered log plus source hashes. The source files remain immutable.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        checkpoint_id: str,
        metadata: Mapping[str, Any],
        mix: np.ndarray,
        sample_rate: int,
    ) -> Path:
        """Atomically save a JSON checkpoint and its rendered stereo preview."""
        if not checkpoint_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in checkpoint_id):
            raise ValueError("checkpoint_id must be a non-empty safe filename")
        data = np.asarray(mix, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 2 or not np.isfinite(data).all():
            raise ValueError("checkpoint mix must be finite stereo audio")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

        mix_path = self.root / f"{checkpoint_id}.wav"
        json_path = self.root / f"{checkpoint_id}.json"
        with tempfile.NamedTemporaryFile(dir=self.root, suffix=".wav", delete=False) as handle:
            temp_mix = Path(handle.name)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.root, suffix=".json", delete=False
        ) as handle:
            temp_json = Path(handle.name)
            json.dump(
                convert_numpy_types(dict(metadata)), handle, indent=2,
                ensure_ascii=False, sort_keys=True,
            )
            handle.flush()
            os.fsync(handle.fileno())
        try:
            sf.write(str(temp_mix), data, sample_rate, subtype="PCM_24")
            os.replace(temp_mix, mix_path)
            os.replace(temp_json, json_path)
            latest_temp = self.root / "LATEST.tmp"
            latest_temp.write_text(checkpoint_id + "\n", encoding="utf-8")
            os.replace(latest_temp, self.root / "LATEST")
        finally:
            for path in (temp_mix, temp_json):
                if path.exists():
                    path.unlink()
        return json_path

    def load_metadata(self, checkpoint_id: str | None = None) -> Dict[str, Any]:
        """Load checkpoint metadata, defaulting to the last committed state."""
        if checkpoint_id is None:
            latest = self.root / "LATEST"
            if not latest.exists():
                raise FileNotFoundError("No offline checkpoint has been committed")
            checkpoint_id = latest.read_text(encoding="utf-8").strip()
        path = self.root / f"{checkpoint_id}.json"
        return json.loads(path.read_text(encoding="utf-8"))
