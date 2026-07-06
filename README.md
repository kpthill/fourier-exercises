# Math Monday: Fourier Transforms & the FFT

Workshop repo — a ~30 min intro followed by open pairing on four activities.
No math background assumed. Full session plan is in [`claude-spec.md`](claude-spec.md).

## Setup

Uses [uv](https://docs.astral.sh/uv/). One command installs Python 3.12 and all deps:

```bash
uv sync
```

Then (re)generate the shared test audio if needed — the files are already
committed under `wav/`, so you can skip this:

```bash
uv run generate_wavs.py
```

Run anything in the project with `uv run <file>` (no venv activation needed).

## Test audio (`wav/`)

| file              | contents                                   |
|-------------------|--------------------------------------------|
| `a440.wav`        | single pure tone, A4 (440 Hz)              |
| `chord.wav`       | C major triad — C4 E4 G4 (261.63/329.63/392 Hz) |
| `chord_noisy.wav` | same chord + Gaussian noise (seeded, reproducible) |
| `dtmf_5.wav`      | phone keypad '5' — 770 Hz + 1336 Hz        |

All are 2 s, 44.1 kHz, 16-bit PCM. `wavtools.load(name, n=...)` reads one back
as a float signal (handles the int16 conversion) and can slice the first `n`
samples for you.

## Activities

Pick one and pair up. They're independent; roughly easy -> spicy.

1. **[`activity1_naive_dft.py`](activity1_naive_dft.py)** — implement the DFT
   from the definition. **Start here.** Fill in two functions, run the file, and
   a built-in test harness gives you pass/fail plus the O(n^2) timing payoff.
2. **Recursive Cooley–Tukey FFT** — speed Activity 1 up to O(n log n).
3. **Applications** — chord detector, DTMF decoder, image compression, spectrogram.
4. **Polynomial & big-integer multiplication via FFT** — the spicy one.

Activities 2–4 aren't scaffolded yet — see `claude-spec.md` for the full prompts
and test progressions.

## Cheat sheet of gotchas

- `freq_hz = k * sample_rate / N` — everyone gets this wrong once.
- Bins above N/2 are the negative frequencies (mirror for real signals) — only look at the first half.
- Naive DFT on a full 2-second WAV will hang; use a slice (`wavtools.load(name, n=4096)`).
- Non-power-of-2 lengths: pad with zeros (matters in Activity 2).
- WAV samples are int16; convert to float before transforming.
