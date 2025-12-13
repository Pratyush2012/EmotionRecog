# src/features.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import librosa


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for audio feature extraction."""
    n_mfcc: int = 40
    include_deltas: bool = False
    # Audio loading
    target_sr: Optional[int] = None  # None = keep original sample rate
    mono: bool = True
    # For numerical stability
    eps: float = 1e-10


def load_audio(path: str | Path, cfg: FeatureConfig) -> tuple[np.ndarray, int]:
    """
    Load an audio file.
    Returns: (y, sr)
    """
    y, sr = librosa.load(str(path), sr=cfg.target_sr, mono=cfg.mono)
    # Avoid issues with completely silent clips (rare, but possible)
    if y.size == 0:
        y = np.zeros(1, dtype=np.float32)
    return y, sr


def mfcc_stats(y: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    """
    Compute MFCC mean/std feature vector.
    Output shape: (2*n_mfcc,)
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg.n_mfcc)  # (n_mfcc, time)
    mu = mfcc.mean(axis=1)
    sd = mfcc.std(axis=1)
    return np.concatenate([mu, sd], axis=0)


def mfcc_stats_with_deltas(y: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    """
    Compute MFCC mean/std plus delta and delta-delta mean/std.
    Output shape: (6*n_mfcc,)
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg.n_mfcc)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)

    feats = [
        mfcc.mean(axis=1), mfcc.std(axis=1),
        d1.mean(axis=1),   d1.std(axis=1),
        d2.mean(axis=1),   d2.std(axis=1),
    ]
    return np.concatenate(feats, axis=0)


def extract_features(path: str | Path, cfg: FeatureConfig = FeatureConfig()) -> np.ndarray:
    """
    Extract features from a single audio file.

    Returns:
        1D numpy array feature vector.
    """
    y, sr = load_audio(path, cfg)

    # Optional: normalize amplitude a bit (helps some models)
    peak = np.max(np.abs(y))
    if peak > cfg.eps:
        y = y / peak

    if cfg.include_deltas:
        return mfcc_stats_with_deltas(y, sr, cfg)
    return mfcc_stats(y, sr, cfg)


def extract_features_batch(
    paths: Iterable[str | Path],
    cfg: FeatureConfig = FeatureConfig(),
    show_progress: bool = True
) -> np.ndarray:
    """
    Extract features for many files.
    Returns:
        X: shape (n_samples, n_features)
    """
    paths = list(paths)  # Convert to list to get length
    if show_progress:
        try:
            from tqdm import tqdm
            feats = [extract_features(p, cfg) for p in tqdm(paths, total=len(paths))]
        except ImportError:
            feats = [extract_features(p, cfg) for p in paths]
    else:
        feats = [extract_features(p, cfg) for p in paths]
    return np.vstack(feats)


def cache_features_npz(
    cache_path: str | Path,
    filepaths: np.ndarray,
    features: np.ndarray,
    labels: Optional[np.ndarray] = None,
    speakers: Optional[np.ndarray] = None
) -> None:
    """
    Save features (and optional labels/groups) to a .npz cache.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        cache_path,
        filepaths=filepaths,
        X=features,
        y=labels if labels is not None else np.array([]),
        speaker=speakers if speakers is not None else np.array([])
    )


def load_cached_features_npz(cache_path: str | Path) -> dict[str, np.ndarray]:
    """
    Load cached features from .npz.
    Returns dict with keys: filepaths, X, y, speaker (some may be empty arrays).
    """
    data = np.load(str(cache_path), allow_pickle=True)
    return {k: data[k] for k in data.files}
