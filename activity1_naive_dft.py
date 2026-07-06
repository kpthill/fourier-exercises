"""Activity 1 — Naive DFT from scratch (the warmup).

Goal: implement the Discrete Fourier Transform straight from the definition,

    X[k] = sum_{n=0}^{N-1}  x[n] * exp(-2*pi*i * k*n / N)

No FFT tricks yet — just the double loop (or one loop + a dot product). That's
Activity 2. Here we only care that it's *correct*.

HOW TO USE THIS FILE
  1. Fill in dft() and idft() below (look for the TODOs).
  2. Run it:   uv run activity1_naive_dft.py
     The test harness underneath will tell you what passes.

You only need to edit the two functions. Everything below `# ---- tests ----`
is already written for you and gives immediate pass/fail feedback.
"""

import cmath
import math
import time

import numpy as np

import wavtools


# ---------------------------------------------------------------------------
# YOUR CODE — implement these two functions
# ---------------------------------------------------------------------------


def dft(x):
    """Return the DFT of sequence x as a list/array of complex numbers.

    X[k] = sum_n x[n] * exp(-2j*pi*k*n/N)

    Hints:
      - N = len(x)
      - cmath.exp(-2j * math.pi * k * n / N) is your spinning exponential.
      - Two nested loops (k over outputs, n over inputs) is totally fine here.
    """
    # TODO: implement me
    raise NotImplementedError("implement dft()")


def idft(X):
    """Return the inverse DFT of X.

    Same shape as dft(), but flip the sign in the exponent and divide by N:
        x[n] = (1/N) * sum_k X[k] * exp(+2j*pi*k*n/N)
    """
    # TODO: implement me
    raise NotImplementedError("implement idft()")


# ---------------------------------------------------------------------------
# ---- tests ----  (already written — just run the file)
# ---------------------------------------------------------------------------


def check(name, passed, detail=""):
    mark = "PASS" if passed else "FAIL"
    line = f"  [{mark}] {name}"
    if detail:
        line += f"  ({detail})"
    print(line)
    return passed


def test_matches_numpy():
    """Sanity check against a trusted library on random inputs of several sizes.

    Includes an odd length on purpose — your naive DFT should handle it, which
    foreshadows why Activity 2's FFT insists on powers of 2.
    """
    print("1. Compare against np.fft.fft on random signals:")
    ok = True
    for N in [1, 2, 7, 8, 16, 37]:
        x = np.random.default_rng(N).standard_normal(N)
        mine = np.asarray(dft(x), dtype=complex)
        ok &= check(f"N={N}", np.allclose(mine, np.fft.fft(x)))
    return ok


def test_known_answers():
    print("2. Known-answer tests:")
    ok = True

    # DFT of an impulse [1,0,0,...] is all ones.
    impulse = [1.0] + [0.0] * 7
    ok &= check("impulse -> all ones", np.allclose(dft(impulse), np.ones(8)))

    # DFT of a constant signal is a spike at k=0 (value N), zero elsewhere.
    const = np.ones(8)
    X = np.asarray(dft(const))
    ok &= check("constant -> spike at k=0", np.isclose(X[0], 8) and np.allclose(X[1:], 0))

    # A pure cosine at bin k puts spikes at k and N-k.
    N, k = 16, 3
    cos = np.cos(2 * np.pi * k * np.arange(N) / N)
    X = np.abs(np.asarray(dft(cos)))
    peaks = set(np.where(X > 1e-6)[0])
    ok &= check(f"cosine at bin {k} -> spikes at {k} and {N - k}", peaks == {k, N - k})
    return ok


def test_find_the_tone():
    print("3. Find the tone in a440.wav:")
    N = 4096  # full 2s is too slow at O(n^2) — take a slice
    sr, x = wavtools.load("a440", n=N)
    X = np.abs(np.asarray(dft(x)))
    k = int(np.argmax(X[: N // 2]))  # only look at the first half (see cheat sheet)
    freq = k * sr / N
    return check("peak frequency ~= 440 Hz", abs(freq - 440) < sr / N, f"got {freq:.1f} Hz")


def test_roundtrip():
    print("4. Inverse round-trip idft(dft(x)) == x:")
    x = np.random.default_rng(1).standard_normal(32)
    back = np.asarray(idft(dft(x)))
    return check("recovers original", np.allclose(back.real, x) and np.allclose(back.imag, 0, atol=1e-9))


def benchmark():
    """Discussion hook: watch O(n^2) quadruple the runtime each time N doubles."""
    print("5. Timing (naive DFT is O(n^2) — watch it quadruple):")
    for N in [1024, 2048, 4096]:
        x = np.random.default_rng(N).standard_normal(N)
        start = time.perf_counter()
        dft(x)
        print(f"     N={N:>5}: {time.perf_counter() - start:6.3f} s")


def main():
    tests = [test_matches_numpy, test_known_answers, test_find_the_tone, test_roundtrip]
    results = []
    for test in tests:
        try:
            results.append(test())
        except NotImplementedError as exc:
            print(f"  (skipped: {exc})")
            results.append(False)
        print()
    if all(results):
        print("All correctness tests passed. Now run the benchmark and feel the O(n^2):\n")
        benchmark()
        print("\n-> That quadrupling is why Activity 2 exists.")
    else:
        print("Some tests are failing (or unimplemented). Fill in dft()/idft() and rerun.")


if __name__ == "__main__":
    main()
