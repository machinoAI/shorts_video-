"""
Loudness normalisation for the master mix (ITU-R BS.1770 style, mono).

The master used to be peak-normalised only, so loudness drifted from video to video and
quiet narration made the music and SFX feel more prominent than the voice. Short-form
platforms play everything at roughly -14 LUFS; we normalise to that with a -1 dBFS
ceiling (soft limiting above it), so every upload sits at a consistent, voice-forward level.
"""

from __future__ import annotations

import numpy as np

TARGET_LUFS = -14.0
CEILING = 10 ** (-1.0 / 20.0)  # -1 dBFS


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """K-weighting: high-shelf (+4 dB above ~1.5 kHz) then high-pass (~38 Hz)."""
    from scipy.signal import lfilter

    # Coefficients from BS.1770-4, re-derived for arbitrary sample rates.
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh = 10 ** (g / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a1 = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    y = lfilter(b1, a1, x)

    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / sr)
    a0 = 1.0 + k / q + k * k
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return lfilter(b2, a2, y)


def integrated_loudness(audio: np.ndarray, sr: int) -> float:
    """Gated integrated loudness in LUFS (mono). Returns -inf for silence."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < int(0.4 * sr):
        x = np.pad(x, (0, int(0.4 * sr) - len(x)))
    y = _k_weight(x, sr)
    block, hop = int(0.4 * sr), int(0.1 * sr)
    starts = range(0, len(y) - block + 1, hop)
    ms = np.array([np.mean(y[s:s + block] ** 2) for s in starts])
    if not len(ms) or np.all(ms <= 0):
        return float("-inf")
    lk = -0.691 + 10 * np.log10(ms + 1e-12)
    abs_gated = ms[lk > -70.0]
    if not len(abs_gated):
        return float("-inf")
    rel_thresh = -0.691 + 10 * np.log10(np.mean(abs_gated)) - 10.0
    rel_gated = ms[(lk > -70.0) & (lk > rel_thresh)]
    if not len(rel_gated):
        return float("-inf")
    return float(-0.691 + 10 * np.log10(np.mean(rel_gated)))


def normalize_loudness(audio: np.ndarray, sr: int, target_lufs: float = TARGET_LUFS,
                       ceiling: float = CEILING) -> np.ndarray:
    """Gain to target LUFS, then soft-limit anything above the ceiling."""
    x = np.asarray(audio, dtype=np.float32)
    current = integrated_loudness(x, sr)
    if not np.isfinite(current):
        return x
    gain = 10 ** ((target_lufs - current) / 20.0)
    gain = float(min(gain, 10 ** (18 / 20.0)))  # never boost more than +18 dB
    y = x * gain
    # Soft knee limiter: linear below 80% of the ceiling, tanh above.
    knee = 0.8 * ceiling
    over = np.abs(y) > knee
    if np.any(over):
        s = np.sign(y[over])
        excess = (np.abs(y[over]) - knee) / (ceiling - knee)
        y[over] = s * (knee + (ceiling - knee) * np.tanh(excess))
    return y.astype(np.float32)
