"""Generate the test WAV files used across all the Fourier pairing activities.

Run once before the session:

    uv run generate_wavs.py

Files land in wav/. They're small, reproducible (the noise is seeded), and safe
to commit so pairs can grab them straight from the repo.
"""

import numpy as np
from scipy.io import wavfile

from pathlib import Path

SR = 44100  # sample rate (Hz)
DURATION = 2.0  # seconds
OUT_DIR = Path(__file__).parent / "wav"

t = np.linspace(0, DURATION, int(DURATION * SR), endpoint=False)


def tone(freq):
    """A pure sine tone at `freq` Hz over the shared time base."""
    return np.sin(2 * np.pi * freq * t)


def save(name, sig):
    """Normalize to full scale and write as 16-bit PCM."""
    sig = sig / np.abs(sig).max()
    path = OUT_DIR / name
    wavfile.write(path, SR, (sig * 32767).astype(np.int16))
    print(f"  wrote {path.relative_to(Path(__file__).parent)}")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    # Seed so chord_noisy.wav is identical for every pair.
    rng = np.random.default_rng(0)

    print("Generating WAV files...")
    save("a440.wav", tone(440))  # single tone: A4
    save("chord.wav", tone(261.63) + tone(329.63) + tone(392.0))  # C major: C4 E4 G4
    save(
        "chord_noisy.wav",
        tone(261.63) + tone(329.63) + tone(392.0) + 0.5 * rng.standard_normal(len(t)),
    )  # same chord + noise
    save("dtmf_5.wav", tone(770) + tone(1336))  # DTMF digit '5'
    print("Done.")


if __name__ == "__main__":
    main()
