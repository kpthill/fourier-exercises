"""Tiny shared helpers for loading the workshop WAV files.

Not required for any activity — you can read WAVs however you like — but this
saves you the int16-to-float dance the cheat sheet warns about.
"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile

WAV_DIR = Path(__file__).parent / "wav"


def load(name, n=None):
    """Load wav/<name> as a float64 signal in roughly [-1, 1].

    Pass `n` to grab just the first n samples (the naive DFT is O(n^2), so a
    2-second clip at 44.1 kHz will hang — slice it first).

    Returns (sample_rate, signal).
    """
    if not name.endswith(".wav"):
        name += ".wav"
    sr, x = wavfile.read(WAV_DIR / name)
    x = x.astype(np.float64) / 32768.0  # int16 -> float
    if n is not None:
        x = x[:n]
    return sr, x
