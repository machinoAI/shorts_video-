"""
The Model Verse — Procedural Lo-Fi Ambient Synth Generator & Dynamic Ducking Engine
Generates copyright-free mathematical synthwave pad progressions (3Blue1Brown aesthetic)
and applies sample-accurate sidechain ducking under local neural narration.
"""

import os
import numpy as np
import soundfile as sf
from typing import Optional

SAMPLE_RATE = 24000

# Frequencies for D Minor / Cybernetic Chalkboard Pad Progression
# Chords: Dm9 -> Bbmaj9 -> Gm9 -> Asus4/A7
CHORD_PROGRESSION = [
    # Dm9: D2 (root), D3, F3, A3, C4, E4
    {"root": 73.42, "notes": [146.83, 174.61, 220.00, 261.63, 329.63]},
    # Bbmaj9: Bb1 (root), Bb2, D3, F3, A3, C4
    {"root": 58.27, "notes": [116.54, 146.83, 174.61, 220.00, 261.63]},
    # Gm9: G1 (root), G2, Bb2, D3, F3, A3
    {"root": 49.00, "notes": [98.00, 116.54, 146.83, 174.61, 220.00]},
    # Asus4 / A7: A1 (root), A2, D3, E3, G3, C#4
    {"root": 55.00, "notes": [110.00, 146.83, 164.81, 196.00, 277.18]}
]

def synthesize_pad_chord(notes: list, root_freq: float, duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesizes a lush, analog detuned pad chord with sub-bass foundation and subtle tape drift."""
    n_samples = int(duration * sr)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    
    # 1. Analog tape wow & flutter LFO (0.28 Hz subtle pitch drift)
    tape_lfo = np.sin(2 * np.pi * 0.28 * t) * 0.0025
    
    chord_wave = np.zeros(n_samples, dtype=np.float32)
    
    # Detuned unison oscillators for each note in the chord
    for f in notes:
        # Voice 1: Center
        v1 = np.sin(2 * np.pi * f * (t + tape_lfo))
        # Voice 2: Sharp detune (+0.18%)
        v2 = np.sin(2 * np.pi * (f * 1.0018) * (t - tape_lfo))
        # Voice 3: Flat detune (-0.18%)
        v3 = np.sin(2 * np.pi * (f * 0.9982) * t)
        # Soft triangle harmonic overtone
        v4 = (2.0 / np.pi) * np.arcsin(np.sin(2 * np.pi * (f * 2.0) * t)) * 0.25
        chord_wave += (v1 + v2 + v3 + v4) * 0.06

    # 2. Sub-bass foundation drone (root frequency + sub octave)
    sub1 = np.sin(2 * np.pi * root_freq * t) * 0.28
    sub2 = np.sin(2 * np.pi * (root_freq * 0.5) * t) * 0.16
    
    # 3. Soft harmonic high bell/chime arpeggio notes
    bell_wave = np.zeros(n_samples, dtype=np.float32)
    arp_rate = 0.50  # note every 0.5 seconds
    n_arps = int(duration / arp_rate)
    for i in range(n_arps):
        arp_time = i * arp_rate
        arp_idx = int(arp_time * sr)
        note_f = notes[(i * 2 + 1) % len(notes)] * 2.0  # octave up
        decay_dur = min(1.2, duration - arp_time)
        if decay_dur > 0.05:
            decay_len = int(decay_dur * sr)
            t_decay = np.linspace(0, decay_dur, decay_len, endpoint=False)
            bell_env = np.exp(-t_decay * 4.5)
            bell_tone = np.sin(2 * np.pi * note_f * t_decay) * bell_env * 0.05
            end_idx = min(arp_idx + decay_len, n_samples)
            avail = end_idx - arp_idx
            bell_wave[arp_idx:end_idx] += bell_tone[:avail]

    # Combine layers
    raw_audio = chord_wave + sub1 + sub2 + bell_wave

    # 4. Soft ADSR Envelope (Gentle swell in and fade out)
    attack_time = min(0.8, duration * 0.25)
    release_time = min(0.8, duration * 0.25)
    env = np.ones(n_samples, dtype=np.float32)
    
    att_samples = int(attack_time * sr)
    rel_samples = int(release_time * sr)
    if att_samples > 0:
        env[:att_samples] = 0.5 * (1 - np.cos(np.linspace(0, np.pi, att_samples)))
    if rel_samples > 0:
        env[-rel_samples:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, rel_samples)))

    audio = raw_audio * env

    # 5. Warm analog tape saturation (tanh soft limiting)
    audio = np.tanh(audio * 1.35) * 0.75
    return audio.astype(np.float32)

def _legacy_ambient_soundtrack(total_duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Generates a full continuous ambient synthwave soundtrack for the exact duration of the short.
    Uses overlapping cross-fading chord cycles for seamless, endless harmonic progression.
    """
    chord_dur = 4.2  # seconds per chord
    overlap = 0.8    # crossfade overlap in seconds
    step = chord_dur - overlap

    n_samples = int(total_duration * sr)
    soundtrack = np.zeros(n_samples + int(chord_dur * sr), dtype=np.float32)

    current_time = 0.0
    chord_idx = 0

    while current_time < total_duration:
        chord_info = CHORD_PROGRESSION[chord_idx % len(CHORD_PROGRESSION)]
        chord_audio = synthesize_pad_chord(
            notes=chord_info["notes"],
            root_freq=chord_info["root"],
            duration=chord_dur,
            sr=sr
        )
        start_idx = int(current_time * sr)
        end_idx = start_idx + len(chord_audio)
        soundtrack[start_idx:end_idx] += chord_audio
        current_time += step
        chord_idx += 1

    # Crop to exact duration
    final_track = soundtrack[:n_samples]

    # Global fade in (first 1.5s) and fade out (last 2.0s)
    fade_in_len = int(1.5 * sr)
    fade_out_len = int(2.0 * sr)
    if fade_in_len < n_samples:
        final_track[:fade_in_len] *= 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade_in_len)))
    if fade_out_len < n_samples:
        final_track[-fade_out_len:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade_out_len)))

    # Gentle low-pass smoothing (removes high harshness)
    filter_kernel_size = 7
    kernel = np.ones(filter_kernel_size, dtype=np.float32) / filter_kernel_size
    final_track = np.convolve(final_track, kernel, mode="same")

    return final_track.astype(np.float32)

# ---------------------------------------------------------------------------------------
# Per-video score (replaces one identical Dm pad loop under every video)
# ---------------------------------------------------------------------------------------
# Six procedural progressions (copyright-free: generated here, never sampled). Each chord is
# (bass MIDI note, voicing MIDI notes). The domain picks a mood family, the spec id picks the
# progression, key offset and tempo, so consecutive videos do not share a soundtrack.
PROGRESSIONS = {
    "dm_mystery":      [(38, [50, 53, 57, 60, 64]), (34, [46, 50, 53, 57, 60]), (31, [43, 46, 50, 53, 57]), (33, [45, 50, 52, 55, 61])],
    "am_hopeful":      [(33, [45, 48, 52, 55, 59]), (29, [41, 45, 48, 52, 57]), (36, [48, 52, 55, 59, 62]), (31, [43, 47, 50, 52, 55])],
    "em_drive":        [(28, [40, 43, 47, 50, 54]), (36, [48, 52, 55, 59]), (31, [43, 47, 50, 55]), (38, [50, 54, 57, 62])],
    "f_lydian_wonder": [(29, [41, 45, 48, 52, 59]), (31, [43, 47, 50, 52, 55]), (28, [40, 43, 47, 50, 55]), (33, [45, 48, 52, 55, 60])],
    "cm_tense":        [(36, [48, 51, 55, 58, 62]), (32, [44, 48, 51, 55, 60]), (39, [51, 55, 58, 62]), (34, [46, 50, 53, 55, 58])],
    "g_bright":        [(31, [43, 47, 50, 54, 57]), (28, [40, 43, 47, 50, 54]), (36, [48, 52, 55, 59, 62]), (38, [50, 54, 57, 59, 62])],
}
DOMAIN_MOODS = {
    "hardware_efficiency": ["em_drive", "cm_tense", "dm_mystery"],
    "multimodal_diffusion": ["f_lydian_wonder", "g_bright", "am_hopeful"],
    "robotics_tamp": ["em_drive", "am_hopeful", "g_bright"],
    "neural_sae": ["dm_mystery", "f_lydian_wonder"],
    "neural_attention": ["am_hopeful", "dm_mystery", "g_bright"],
    "neural_moe": ["em_drive", "cm_tense"],
    "algorithmic_search": ["cm_tense", "dm_mystery", "em_drive"],
    "quantitative_benchmark": ["em_drive", "g_bright"],
}
# Layer levels per narrative role: the score builds toward the proof and resolves at the loop.
ROLE_LAYERS = {
    "hook":         {"pad": 0.75, "arp": 0.00, "perc": 0.0},
    "stakes":       {"pad": 1.00, "arp": 0.25, "perc": 0.0},
    "key_idea":     {"pad": 1.00, "arp": 0.60, "perc": 0.0},
    "how_it_works": {"pad": 1.00, "arp": 0.85, "perc": 0.45},
    "proof":        {"pad": 1.05, "arp": 1.00, "perc": 1.00},
    "loop_close":   {"pad": 0.85, "arp": 0.20, "perc": 0.0},
}


def _hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def _pad_chord(voicing: list, bass: float, duration: float, sr: int, brightness: float) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n) / sr
    lfo = np.sin(2 * np.pi * 0.21 * t) * 0.002
    wave = np.zeros(n, dtype=np.float32)
    for f in (_hz(m) for m in voicing):
        wave += (np.sin(2 * np.pi * f * (t + lfo)) + np.sin(2 * np.pi * f * 1.0021 * t)
                 + np.sin(2 * np.pi * f * 0.9979 * (t - lfo))) * 0.05
        wave += np.sin(2 * np.pi * 2 * f * t) * 0.012 * brightness
    fb = _hz(bass)
    wave += np.sin(2 * np.pi * fb * t) * 0.22 + np.sin(2 * np.pi * fb * 2 * t) * 0.06
    att = min(int(0.9 * sr), n // 3)
    rel = min(int(0.9 * sr), n // 3)
    env = np.ones(n, dtype=np.float32)
    env[:att] = 0.5 * (1 - np.cos(np.linspace(0, np.pi, att)))
    env[-rel:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, rel)))
    return (wave * env).astype(np.float32)


def _pluck(freq: float, sr: int, length: float = 0.55) -> np.ndarray:
    t = np.arange(int(length * sr)) / sr
    tone = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 2 * freq * t) + 0.12 * np.sin(2 * np.pi * 3 * freq * t)
    env = np.exp(-t * 7.0) * np.minimum(1.0, t / 0.003)
    return (tone * env * 0.09).astype(np.float32)


def _kick(sr: int) -> np.ndarray:
    t = np.arange(int(0.32 * sr)) / sr
    freq = 46 + 74 * np.exp(-t * 32)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    return (np.sin(phase) * np.exp(-t * 10) * 0.32).astype(np.float32)


def _shaker(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(0.07 * sr)
    noise = np.diff(rng.standard_normal(n + 1)).astype(np.float32)
    return noise * np.exp(-np.arange(n) / sr * 55) * 0.035


def _riser(duration: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(duration * sr)
    noise = rng.standard_normal(n).astype(np.float32)
    # progressively brighter: blend lowpassed and differenced noise
    lp = np.convolve(noise, np.ones(24) / 24, mode="same")
    hp = np.concatenate([[0.0], np.diff(noise)]).astype(np.float32)
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    mix = lp * (1 - ramp) + hp * 0.5 * ramp
    return (mix * (ramp ** 2.2) * 0.10).astype(np.float32)


def _role_at(t: float, sections: list) -> str:
    role = sections[0][1] if sections else "stakes"
    for start, r in sections:
        if t >= start:
            role = r
    return role


def generate_score(total_duration: float, sr: int = SAMPLE_RATE, seed: int = 0,
                   sections: Optional[list] = None, domain: Optional[str] = None) -> np.ndarray:
    """
    Seeded, role-aware background score.
    sections: [(start_seconds, role), ...] with roles from pipeline.prosody (hook, stakes,
    key_idea, how_it_works, proof, loop_close). Layers enter and leave with the story.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    family = DOMAIN_MOODS.get(str(domain or ""), list(PROGRESSIONS.keys()))
    prog_name = family[int(rng.integers(0, len(family)))]
    chords = PROGRESSIONS[prog_name]
    rot = int(rng.integers(0, len(chords)))
    chords = chords[rot:] + chords[:rot] if prog_name not in ("dm_mystery",) else chords
    transpose = int(rng.integers(-2, 3))
    bpm = float(rng.uniform(84, 104))
    beat = 60.0 / bpm
    chord_len = beat * (4 if prog_name in ("em_drive", "cm_tense") else 8)
    if not sections:
        frac = [(0.0, "hook"), (0.07, "stakes"), (0.27, "key_idea"), (0.45, "how_it_works"), (0.68, "proof"), (0.88, "loop_close")]
        sections = [(f * total_duration, r) for f, r in frac]
    sections = sorted(sections)
    n = int(total_duration * sr)
    pad = np.zeros(n + int(chord_len * sr) + sr, dtype=np.float32)
    arp = np.zeros_like(pad)
    perc = np.zeros_like(pad)
    brightness = float(rng.uniform(0.6, 1.2))

    # Pad: chord changes on the grid; the loop-close section resolves to the first chord.
    loop_start = next((s for s, r in sections if r == "loop_close"), None)
    t0, ci = 0.0, 0
    while t0 < total_duration:
        bass, voicing = chords[ci % len(chords)]
        if loop_start is not None and t0 >= loop_start - 0.05:
            bass, voicing = chords[0]
        dur = chord_len + 0.9
        seg = _pad_chord([m + transpose for m in voicing], bass + transpose, dur, sr, brightness)
        i0 = int(t0 * sr)
        pad[i0:i0 + len(seg)] += seg
        t0 += chord_len
        ci += 1

    # Arpeggio on 8th notes, pattern picked per video.
    patterns = [[0, 2, 1, 3, 2, 4, 3, 1], [0, 1, 2, 3, 4, 3, 2, 1], [0, 3, 1, 4, 2, 4, 1, 3], [0, 2, 4, 2, 1, 3, 4, 3]]
    pattern = patterns[int(rng.integers(0, len(patterns)))]
    step, k = beat / 2.0, 0
    plucks = {}
    t = 0.0
    while t < total_duration:
        role = _role_at(t, sections)
        lvl = ROLE_LAYERS.get(role, ROLE_LAYERS["stakes"])["arp"]
        if lvl > 0:
            ci = int(t // chord_len)
            bass, voicing = chords[ci % len(chords)]
            if loop_start is not None and t >= loop_start:
                bass, voicing = chords[0]
            note = voicing[pattern[k % len(pattern)] % len(voicing)] + 12 + transpose
            if note not in plucks:
                plucks[note] = _pluck(_hz(note), sr)
            p = plucks[note] * lvl * (0.85 + 0.3 * float(rng.random()))
            i0 = int(t * sr)
            arp[i0:i0 + len(p)] += p[: max(0, len(arp) - i0)]
        t += step
        k += 1

    # Soft percussion: kick on 1 and 3, shaker on the off-beats.
    kick = _kick(sr)
    t, b = 0.0, 0
    while t < total_duration:
        role = _role_at(t, sections)
        lvl = ROLE_LAYERS.get(role, ROLE_LAYERS["stakes"])["perc"]
        if lvl > 0:
            i0 = int(t * sr)
            if b % 2 == 0:
                perc[i0:i0 + len(kick)] += kick[: max(0, len(perc) - i0)] * lvl
            sh = _shaker(sr, rng)
            j0 = int((t + beat / 2) * sr)
            perc[j0:j0 + len(sh)] += sh[: max(0, len(perc) - j0)] * lvl
        t += beat
        b += 1

    # Pad level follows the story (smoothed), plus a riser into the proof.
    times = np.arange(len(pad)) / sr
    pad_lvl = np.array([ROLE_LAYERS.get(_role_at(x, sections), ROLE_LAYERS["stakes"])["pad"]
                        for x in times[::240]], dtype=np.float32)
    pad_env = np.interp(times, times[::240], np.convolve(pad_lvl, np.ones(25) / 25, mode="same"))
    mix = pad * pad_env + arp + perc
    proof_start = next((s for s, r in sections if r == "proof"), None)
    if proof_start and proof_start > 2.0:
        rs = _riser(1.6, sr, rng)
        i0 = int((proof_start - 1.6) * sr)
        mix[i0:i0 + len(rs)] += rs

    out = mix[:n]
    fade_in, fade_out = int(0.6 * sr), int(1.2 * sr)
    if fade_in < n:
        out[:fade_in] *= 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade_in)))
    if fade_out < n:
        out[-fade_out:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade_out)))
    out = np.tanh(out * 1.2) * 0.90
    return out.astype(np.float32)


def generate_lofi_ambient_soundtrack(total_duration: float, sr: int = SAMPLE_RATE, seed: Optional[int] = None,
                                     sections: Optional[list] = None, domain: Optional[str] = None) -> np.ndarray:
    """
    Background music for one video. With a seed (the pipeline passes one per video) this is
    a per-video score that follows the narration's sections; without one it is the original
    looping Dm ambient pad, kept for backwards compatibility.
    """
    if seed is None and sections is None:
        return _legacy_ambient_soundtrack(total_duration, sr=sr)
    return generate_score(total_duration, sr=sr, seed=seed or 0, sections=sections, domain=domain)


def compute_dynamic_ducking_envelope(
    narration: np.ndarray,
    sr: int = SAMPLE_RATE,
    duck_gain: float = 0.10,    # -20 dB during voiceover
    normal_gain: float = 0.32,  # -10 dB during breath pauses & outro
    threshold: float = 0.018,
    attack_ms: float = 80.0,
    release_ms: float = 350.0
) -> np.ndarray:
    """
    Computes sample-accurate sidechain ducking envelope from narration signal.
    Ducks background music smoothly when speech is present, and swells up during pauses.
    """
    n_samples = len(narration)
    
    # 1. Compute instant power / rectified amplitude
    rectified = np.abs(narration)
    
    # Block-level RMS energy window (20ms frames)
    frame_len = int(0.020 * sr)
    if frame_len > 0:
        kernel = np.ones(frame_len, dtype=np.float32) / frame_len
        smoothed_power = np.sqrt(np.convolve(rectified ** 2, kernel, mode="same") + 1e-9)
    else:
        smoothed_power = rectified

    # 2. Target gain vector based on voice activity
    is_speaking = smoothed_power > threshold
    target_gain = np.where(is_speaking, duck_gain, normal_gain).astype(np.float32)

    # 3. Dynamic Attack & Release Filter
    # Fast attack: drops quickly to keep speech intelligible
    # Smooth release: swells naturally without pumping or flutter
    alpha_attack = 1.0 - np.exp(-1.0 / (sr * (attack_ms / 1000.0)))
    alpha_release = 1.0 - np.exp(-1.0 / (sr * (release_ms / 1000.0)))

    envelope = np.zeros(n_samples, dtype=np.float32)
    current_gain = normal_gain

    # Run vectorized downsampled filter for blazing speed, then interpolate
    step = 40  # filter every 40 samples (~1.6ms resolution)
    down_targets = target_gain[::step]
    down_env = np.zeros(len(down_targets), dtype=np.float32)
    
    for i in range(len(down_targets)):
        target = down_targets[i]
        if target < current_gain:
            current_gain += alpha_attack * step * (target - current_gain)
        else:
            current_gain += alpha_release * step * (target - current_gain)
        down_env[i] = current_gain

    # Interpolate back to full sample rate
    xp = np.arange(len(down_env)) * step
    x_full = np.arange(n_samples)
    envelope = np.interp(x_full, xp, down_env).astype(np.float32)
    return envelope

def mix_master_audio(
    narration: np.ndarray,
    soundtrack: np.ndarray,
    sfx: Optional[np.ndarray] = None,
    sr: int = SAMPLE_RATE,
    duck_gain: float = 0.10,
    normal_gain: float = 0.32
) -> np.ndarray:
    """
    Produces final master audio by sidechain ducking the soundtrack under narration,
    overlaying procedural SFX, and applying soft master limiting.
    """
    total_len = len(narration)
    
    # Ensure soundtrack matches total length
    if len(soundtrack) < total_len:
        pad = np.zeros(total_len - len(soundtrack), dtype=np.float32)
        soundtrack = np.concatenate([soundtrack, pad])
    else:
        soundtrack = soundtrack[:total_len]

    # Compute and apply dynamic ducking envelope
    duck_env = compute_dynamic_ducking_envelope(
        narration=narration,
        sr=sr,
        duck_gain=duck_gain,
        normal_gain=normal_gain
    )
    ducked_music = soundtrack * duck_env

    # Base mix
    master = narration * 0.95 + ducked_music

    # Overlay SFX if present
    if sfx is not None:
        sfx_matched = sfx[:total_len] if len(sfx) >= total_len else np.pad(sfx, (0, total_len - len(sfx)))
        master += sfx_matched * 0.70

    # Broadcast Ceiling Limiter (prevents clipping, targets -0.5 dB peak = 0.94)
    peak = np.max(np.abs(master))
    if peak > 0.94:
        master = master * (0.94 / peak)

    return master.astype(np.float32)

if __name__ == "__main__":
    test_dur = 15.0
    print(f"🎵 Generating test Lo-Fi ambient synth track ({test_dur}s)...")
    music = generate_lofi_ambient_soundtrack(test_dur)
    os.makedirs("public/audio", exist_ok=True)
    sf.write("public/audio/test_ambient_synth.wav", music, SAMPLE_RATE)
    print("✅ Test soundtrack saved to public/audio/test_ambient_synth.wav")
