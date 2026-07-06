# Math Monday: Fourier Transforms & the FFT

**Format:** ~30 min intro → open pairing session
**Audience:** professional programmers, no math background assumed
**Languages:** examples in Python, but every activity is language-agnostic

---

## Part 1: The Introduction (~30 min)

### Recommended: video-based intro

The strongest option is to show (portions of) these two videos, with you pausing to add commentary and connect to the activities:

1. **3Blue1Brown — "But what is the Fourier Transform? A visual introduction"** (~20 min)
   https://www.youtube.com/watch?v=spUNpyF58BY
   The "wrap the signal around a circle at different speeds and watch the center of mass" visual is the single best intuition pump for the DFT. If short on time, the first ~12 minutes carry the core idea.

2. **Reducible — "The Fast Fourier Transform (FFT): Most Ingenious Algorithm Ever?"** (~28 min)
   https://www.youtube.com/watch?v=h7apO7q16V0
   Aimed exactly at programmers: builds up FFT via polynomial multiplication and the divide-and-conquer trick. Too long to show in full — show the segment on evaluating at ±pairs / roots of unity (roughly minutes 8–18), or just steal its framing for your own slides.

**Suggested 30-min structure:**
- (5 min) Motivation: "a signal is a sum of pure tones; the DFT tells you the recipe." Play a chord WAV, show its spectrum plot. Promise: "by end of pairing you can write the code that produces this plot."
- (12 min) 3Blue1Brown segment on winding/center-of-mass, then translate to the discrete formula: `X[k] = Σ x[n] · e^(−2πi·kn/N)` — emphasize this is literally a dot product of the signal against a spinning complex exponential, and in code it's 4 lines.
- (8 min) Complexity: naive is O(n²). Sketch the even/odd split → two half-size DFTs + O(n) combine → O(n log n). Don't fully derive; the pairing activity is the derivation.
- (5 min) Tour of the four activities, let people self-select and form pairs.

### Text alternatives (for people who prefer reading / for the channel post)

- **Better Explained — "An Interactive Guide to the Fourier Transform"**: https://betterexplained.com/articles/an-interactive-guide-to-the-fourier-transform/ — the "smoothie → recipe" framing, very gentle.
- **Jake VanderPlas — "Understanding the FFT Algorithm"**: https://jakevdp.github.io/blog/2013/08/28/understanding-the-fft/ — Python-first walkthrough from naive DFT to vectorized FFT. This is essentially the answer key for Activities 1–2, so share it *after* or flag it as spoilers.

---

## Part 2: Pairing Activities

### Shared setup (do this before the session)

Pre-generate test WAV files so pairs skip straight to the interesting part. Run this once and drop the files in a shared channel/repo:

```python
import numpy as np
from scipy.io import wavfile

SR = 44100  # sample rate
t = np.linspace(0, 2.0, 2 * SR, endpoint=False)

def tone(freq): return np.sin(2 * np.pi * freq * t)

def save(name, sig):
    sig = sig / np.abs(sig).max()
    wavfile.write(name, SR, (sig * 32767).astype(np.int16))

save("a440.wav", tone(440))                                  # single tone: A4
save("chord.wav", tone(261.63) + tone(329.63) + tone(392.0)) # C major: C4 E4 G4
save("chord_noisy.wav",
     tone(261.63) + tone(329.63) + tone(392.0)
     + 0.5 * np.random.randn(len(t)))                        # same chord + noise
save("dtmf_5.wav", tone(770) + tone(1336))                   # DTMF digit '5'
```

Python pairs need: `pip install numpy scipy matplotlib`. Non-Python pairs only need a WAV reader (the format is simple; reading 16-bit PCM WAV by hand is itself a fine 20-minute warmup).

Useful constant for everyone: note frequencies are `440 · 2^((m−69)/12)` where m is the MIDI note number.

---

### Activity 1: Naive DFT from scratch (easiest — good warmup for everyone)

**Prompt:** Implement the DFT directly from the definition:

```
X[k] = Σ_{n=0}^{N−1} x[n] · e^(−2πi·k·n/N)
```

No FFT tricks — just the double loop (or one loop + a vectorized dot product). In Python, `import cmath` and you're done; ~10 lines.

**Then test it:**
1. **Sanity check vs. a library.** `np.allclose(your_dft(x), np.fft.fft(x))` on random inputs of a few sizes (including odd N — foreshadows why Activity 2 wants powers of 2).
2. **Known-answer tests:** the DFT of an impulse `[1,0,0,...,0]` is all ones; the DFT of a constant signal is a spike at k=0; a pure cosine at bin frequency k puts spikes at k and N−k.
3. **Find the tone.** Load `a440.wav`, take the DFT of a slice (e.g. 4096 samples — full 2s is slow at O(n²)!), find the k with max `|X[k]|`, convert to Hz via `freq = k · SR / N`. You should get ≈440.
4. **Inverse DFT:** implement the inverse (same formula, flipped sign in the exponent, divide by N), check round-trip `idft(dft(x)) ≈ x`.

**Discussion hook:** time the naive DFT at N = 1024, 2048, 4096. Watch it quadruple. That's the motivation for Activity 2.

---

### Activity 2: Recursive Cooley–Tukey FFT (the centerpiece)

**Prompt:** Speed up Activity 1 to O(n log n). The key identity: split x into even-indexed and odd-indexed samples, take the DFT of each half (recursively!), and combine:

```
X[k]        = E[k] + w^k · O[k]
X[k + N/2]  = E[k] − w^k · O[k]        where w = e^(−2πi/N),  k in [0, N/2)
```

Restrict to N a power of 2; base case N=1 is `X = x`.

**Setup notes:**
- ~15 lines of Python recursively. Pairs who finish fast can do an iterative in-place version (bit-reversal permutation) — that's the classic "hard mode."
- Pad or slice signals to a power-of-2 length before transforming.

**Then test it:**
1. Same correctness checks as Activity 1: compare against `np.fft.fft` and against your own naive DFT on random inputs, N = 1, 2, 4, ..., 4096.
2. **Benchmark it.** Plot runtime of naive vs. recursive FFT for N = 2^8 ... 2^14. The n² vs n·log n curves separating is the payoff moment.
3. Rerun the tone-finder from Activity 1 on the *full* 2-second WAV (N = 2^17 after padding). Naive DFT would take minutes; yours should be near-instant.

**Discussion hook:** why does the even/odd split work? (Because e^(−2πi·k(2m)/N) = e^(−2πi·km/(N/2)) — the even samples "see" a half-size DFT.)

---

### Activity 3: Applications — chord detector, DTMF decoder, image compression (most fun, no algorithm work required)

These use a library FFT (`np.fft.fft` / `scipy.fft`) or the pair's own from Activity 2. Good for pairs who want to *use* the transform rather than implement it.

**3a. Chord detector.** Load `chord.wav`, FFT a window, find spectral peaks, map frequencies to note names. Expected output: `C4 E4 G4 → C major`.
- Peak-finding tip: don't just take the top-3 bins — adjacent bins around one peak dominate. Either use `scipy.signal.find_peaks` on `|X|` with a `distance` parameter, or greedily take maxima while zeroing out ±10 bins around each.
- Test progression: `a440.wav` (one peak) → `chord.wav` (three peaks) → `chord_noisy.wav` (does your peak threshold survive noise?).
- Extension: record yourself playing a real chord on a phone and run it. Real instruments have harmonics — suddenly you need to think about which peaks are fundamentals. Great rabbit hole.

**3b. DTMF phone-tone decoder.** Every phone keypad digit is exactly two tones (rows: 697/770/852/941 Hz; cols: 1209/1336/1477/1633 Hz). Decode `dtmf_5.wav` → should find 770 + 1336 → `5`.
- Extension: generate a WAV of a full phone number (each digit ~200 ms, gaps between), then decode it — now you need to segment the signal into windows first. This is a mini spectrogram.

**3c. Image compression.** Take the 2D FFT of a grayscale image (`np.fft.fft2`), zero out all coefficients below a magnitude threshold, inverse transform, compare visually.
- Setup: `from scipy import datasets; img = datasets.face(gray=True)` (or any photo via `matplotlib.image.imread`).
- Test: plot original vs. reconstructed at 90%, 99%, 99.9% of coefficients zeroed. 99% still looking decent is the "wow" result. Report the compression ratio.
- Discussion hook: JPEG really does (roughly) this, but with the DCT on 8×8 blocks — ask why blocks might beat a whole-image transform.

**3d. Spectrogram (stretch).** Slide a window (e.g. 2048 samples, 50% overlap) across a signal, FFT each window, stack the magnitude columns into an image (`plt.imshow` with log color scale). Run it on the DTMF phone-number WAV from 3b and *read the phone number off the plot*.

---

### Activity 4: Polynomial & big-integer multiplication via FFT (spiciest)

**Prompt:** Multiplying two polynomials of degree n is O(n²) coefficient-by-coefficient — but pointwise multiplication of their *values* is O(n). So: evaluate both polynomials at 2n points (FFT), multiply pointwise, interpolate back (inverse FFT). Total O(n log n).

**Steps:**
1. Represent polynomials as coefficient arrays. Pad both to length ≥ deg(a)+deg(b)+1, rounded up to a power of 2.
2. `c = ifft(fft(a) · fft(b))`, take real parts, round.
3. **Test:** multiply small polynomials against a naive O(n²) convolution (`np.convolve`). Then random coefficient arrays of length 1000 — `np.allclose` against `np.convolve`.
4. **Big integers:** a base-10 integer *is* a polynomial evaluated at x=10 with digit coefficients. Multiply two 10,000-digit numbers: FFT-multiply the digit arrays, then propagate carries. Verify against Python's native bigint `*`.

**Failure mode to watch for (this is the interesting part):** floating-point error. With enough digits, the rounded coefficients come out wrong. Test where it breaks: keep doubling the digit count until verification fails. Discussion hooks: larger bases (fewer coefficients, bigger values — which wins?), and the existence of the exact-arithmetic fix (NTT — FFT over integers mod a prime) for pairs who want to go deeper.

---

## Cheat sheet of gotchas (post this after pairing starts)

- `freq_hz = k * sample_rate / N` — everyone gets this wrong once.
- Bins above N/2 are the negative frequencies (conjugate mirror for real signals) — only look at the first half.
- Naive DFT on a full 2-second WAV will hang; use a slice.
- Non-power-of-2 lengths: pad with zeros.
- WAV samples are int16; convert to float before transforming.
