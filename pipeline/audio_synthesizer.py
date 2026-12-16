"""
The Model Verse — Multi-Category Audio Synthesizer, SFX Mixer & Lo-Fi Ducking Engine
Synthesizes Kokoro-82M neural speech (am_adam), procedural SFX, and mixes
procedural Lo-Fi ambient synthpad soundtracks with dynamic sidechain ducking.
"""

import os
import json
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Optional
from kokoro_onnx import Kokoro
from pipeline.config import (
    KOKORO_MODEL_PATH, KOKORO_VOICES_PATH, SAMPLE_RATE,
    DEFAULT_VOICE, DEFAULT_SPEED, PUBLIC_DIR,
    ENABLE_BG_MUSIC, DEFAULT_DUCK_GAIN, DEFAULT_NORMAL_GAIN, CUSTOM_BG_MUSIC_PATH
)
from scripts.sfx_generator import (
    load_sfx, generate_all_sfx,
    create_whoosh, create_click, create_pop, create_glass_ping,
    create_laser_dispatch, create_sub_impact, create_brand_chime
)
from scripts.synth_music_generator import (
    generate_lofi_ambient_soundtrack, mix_master_audio
)
from pipeline.aligner import AcousticForcedAligner, generate_kinetic_sfx_cues

def ensure_kokoro_models():
    """Ensures Kokoro ONNX model and voices are downloaded."""
    os.makedirs(os.path.dirname(KOKORO_MODEL_PATH), exist_ok=True)
    import urllib.request
    import ssl
    try:
        import certifi
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ssl_ctx = ssl._create_unverified_context()

    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_ctx))
    urllib.request.install_opener(opener)
    
    if not os.path.exists(KOKORO_MODEL_PATH):
        print(f"📥 Downloading kokoro-v1.0.onnx from official release...")
        url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
        urllib.request.urlretrieve(url, KOKORO_MODEL_PATH)
        print("✅ kokoro-v1.0.onnx downloaded successfully.")

    if not os.path.exists(KOKORO_VOICES_PATH):
        print(f"📥 Downloading voices-v1.0.bin from official release...")
        url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
        urllib.request.urlretrieve(url, KOKORO_VOICES_PATH)
        print("✅ voices-v1.0.bin downloaded successfully.")


def synthesize_audio_for_spec(
    spec_data: dict,
    voice: Optional[str] = None,
    speed: Optional[float] = None,
    enable_music: bool = ENABLE_BG_MUSIC,
    duck_gain: float = DEFAULT_DUCK_GAIN,
    normal_gain: float = DEFAULT_NORMAL_GAIN,
    custom_music_path: Optional[str] = None,
    provider: Optional[str] = None,
    language: Optional[str] = None
) -> dict:
    """
    Synthesizes speech using the unified neural voice router (ElevenLabs, Sarvam AI, Kokoro fallback),
    generates procedural SFX, and mixes an ambient synth soundtrack with dynamic ducking.
    Returns: {"master_audio": str, "narration_audio": str, "soundtrack_audio": str, "timing_data": list, "total_duration": float}
    """
    from pipeline.voice_engine import UnifiedVoiceRouter

    os.makedirs(PUBLIC_DIR, exist_ok=True)
    spec_id = spec_data.get("id", "short")
    narration_out = os.path.join(PUBLIC_DIR, f"{spec_id}_narration.wav")
    soundtrack_out = os.path.join(PUBLIC_DIR, f"{spec_id}_soundtrack.wav")
    master_out = os.path.join(PUBLIC_DIR, f"{spec_id}_master_audio.wav")

    lang = language or spec_data.get("language") or spec_data.get("lang") or "en"
    prov = provider or spec_data.get("tts_provider") or os.environ.get("TTS_PROVIDER", "auto")
    effective_speed = speed if speed is not None else DEFAULT_SPEED
    effective_voice = voice or spec_data.get("voice")

    print(f"🎙️ Synthesizing narration for '{spec_data.get('title', spec_id)}' (Provider: {prov}, Lang: {lang}, Voice: {effective_voice or 'default'}, Speed: {effective_speed}x)...")

    router = UnifiedVoiceRouter()
    
    # Initialize acoustic aligner (using Kokoro tokenizer if available for phonetic precision)
    tokenizer = None
    try:
        if os.path.exists(KOKORO_MODEL_PATH) and os.path.exists(KOKORO_VOICES_PATH):
            kokoro = Kokoro(KOKORO_MODEL_PATH, KOKORO_VOICES_PATH)
            tokenizer = kokoro.tokenizer
    except Exception:
        tokenizer = None
    aligner = AcousticForcedAligner(tokenizer=tokenizer)

    sr = SAMPLE_RATE
    all_audio = []
    current_time = 0.0
    timing_data = []

    # Delivery plan: pace by narrative role, sentence-level delivery for local voices,
    # designed pauses (longer before the key idea and the proof), per-video rhythm.
    from pipeline.prosody import build_prosody_plan, trim_silence
    plan = build_prosody_plan(spec_data, base_speed=effective_speed, provider=prov)
    spec_data["prosody_plan"] = plan.to_dict()
    print(f"🎼 Prosody plan: {'sentence-level' if plan.split_sentences else 'beat-level'} delivery, "
          f"speeds {[b.speed for b in plan.beats]}, pauses {[b.pause_after for b in plan.beats]}")

    beats = spec_data.get("beats", [])
    for idx, (beat, bp) in enumerate(zip(beats, plan.beats)):
        text = beat["text"]
        pieces = []
        meta = {}
        for seg in bp.segments:
            context = {}
            if not plan.split_sentences:
                # Paid voices read the whole beat; neighbouring beats give them the context
                # they need to keep intonation continuous across separate requests.
                context = {
                    "previous_text": beats[idx - 1]["text"] if idx > 0 else None,
                    "next_text": beats[idx + 1]["text"] if idx + 1 < len(beats) else None,
                }
            samples, sr, meta = router.synthesize_beat(
                text=seg.text,
                voice=effective_voice,
                speed=seg.speed,
                language=lang,
                provider=prov,
                **context
            )
            samples = trim_silence(np.asarray(samples, dtype=np.float32), sr)
            pieces.append(samples)
            if seg.gap_after > 0:
                pieces.append(np.zeros(int(seg.gap_after * sr), dtype=np.float32))
        samples = np.concatenate(pieces) if pieces else np.zeros(int(0.2 * sr), dtype=np.float32)
        dur = len(samples) / sr
        start = current_time
        end = start + dur
        pause_dur = bp.pause_after

        # Run Acoustic Forced Alignment on this beat
        word_timings = aligner.align_audio_segment(
            audio=samples,
            text=text,
            sample_rate=sr,
            beat_offset=start
        )

        timing_data.append({
            "beat_id": beat["beat_id"],
            "role": bp.role,
            "text": text,
            "visual_focus": beat.get("visual_focus", ""),
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(dur, 2),
            "slot_duration": round(dur + pause_dur, 2),
            "word_timings": word_timings,
            "provider": meta.get("provider", "tts"),
            "model": meta.get("model", ""),
            "voice": meta.get("voice_id") or meta.get("speaker") or meta.get("voice"),
            "speed": bp.speed,
        })
        provider_badge = meta.get("provider", "tts").upper()
        print(f"   Beat {beat['beat_id']} [{bp.role} | {start:.2f}s -> {end:.2f}s | {provider_badge} {bp.speed:.2f}x | pause {pause_dur:.2f}s]: \"{text[:45]}...\"")
        all_audio.append(samples)
        all_audio.append(np.zeros(int(pause_dur * sr), dtype=np.float32))
        current_time = end + pause_dur

    narration_audio = np.concatenate(all_audio)
    total_len = len(narration_audio)
    total_duration = total_len / sr

    # TTS edge silence is trimmed per segment above and the remaining pauses are designed,
    # so the old gap compressor (which squeezed every pause to 150 ms) is off by default.
    if os.getenv("DEAD_AIR_COMPRESSION", "off").strip().lower() in ("1", "on", "true", "legacy"):
        try:
            from pipeline.audio_generator import compress_dead_air
            deadair_res = compress_dead_air(
                audio_source=narration_audio,
                cues=timing_data,
                floor_ms=250.0,
                target_gap_ms=150.0,
                sample_rate=sr
            )
            if deadair_res.get("cuts_count", 0) > 0:
                comp_seg = deadair_res["audio"]
                comp_samples = np.array(comp_seg.get_array_of_samples(), dtype=np.float32) / 32767.0
                if len(comp_samples) > 0:
                    narration_audio = comp_samples
                    total_len = len(narration_audio)
                    total_duration = total_len / sr
                    timing_data = deadair_res["adjusted_cues"]
                    print(f"✂️ [Dead-Air Compression] Tightened {deadair_res['cuts_count']} gaps")
        except Exception as e_deadair:
            print(f"⚠️ Notice applying dead-air compression: {e_deadair}")

    # Keep the spec's beat timing in sync with the audio that was actually produced.
    for b in spec_data.get("beats", []):
        for td in timing_data:
            if td["beat_id"] == b.get("beat_id"):
                b["start"] = td["start"]
                b["end"] = td["end"]
                b["duration"] = td.get("duration", round(td["end"] - td["start"], 2))
                b["slot_duration"] = td.get("slot_duration", b.get("slot_duration"))
                b["role"] = b.get("role") or td.get("role")
                if "word_timings" in td:
                    b["word_timings"] = td["word_timings"]

    sf.write(narration_out, narration_audio, sr)
    print(f"   Total speech duration: {total_duration:.2f}s (Cache hits: {router.cache.stats['hits']})")

    # Kinetic Subtitles & Phrase Chunks (SRT & ASS Export)
    srt_out = os.path.join(PUBLIC_DIR, f"{spec_id}.srt")
    ass_out = os.path.join(PUBLIC_DIR, f"{spec_id}.ass")
    caption_chunks = []
    try:
        from pipeline.subtitle_generator import generate_phrase_chunks, export_srt, export_ass
        enriched_beats = []
        for b in beats:
            b_copy = dict(b)
            for td in timing_data:
                if td["beat_id"] == b.get("beat_id"):
                    b_copy["word_timings"] = td.get("word_timings", [])
                    b_copy["start"] = td["start"]
                    b_copy["end"] = td["end"]
            enriched_beats.append(b_copy)
        caption_chunks = generate_phrase_chunks(enriched_beats)
        export_srt(caption_chunks, srt_out)
        export_ass(caption_chunks, ass_out, title=spec_data.get("title", spec_id))
    except Exception as e:
        print(f"⚠️ Notice generating subtitles: {e}")

    # Tactile Foley SFX Synthesizer & Spatial Track Mixer
    sfx_out = os.path.join(PUBLIC_DIR, f"{spec_id}_sfx_track.wav")
    sfx_track = np.zeros(total_len, dtype=np.float32)

    # Procedurally align SFX cues to exact acoustic word boundaries & Manim visual moments
    domain = spec_data.get("domain_taxonomy", "robotics_tamp")
    sfx_cues = generate_kinetic_sfx_cues(timing_data, domain_taxonomy=domain, spec=spec_data)
    print(f"🔊 [Tactile SFX Engine] Mixed {len(sfx_cues)} tactile Foley cues across {len(timing_data)} beats...")

    for cue in sfx_cues:
        ts = cue["timestamp"]
        sound_type = cue["sound_type"]
        vol = cue.get("volume", 0.35)
        if ts < total_duration:
            sfx_data = load_sfx(sound_type, sr=sr)
            start_idx = int(ts * sr)
            end_idx = min(start_idx + len(sfx_data), total_len)
            avail = end_idx - start_idx
            if avail > 0:
                sfx_track[start_idx:end_idx] += sfx_data[:avail] * vol

    # Peak normalize sfx_track to prevent harsh transients
    sfx_peak = np.max(np.abs(sfx_track))
    if sfx_peak > 0.85:
        sfx_track = sfx_track * (0.85 / sfx_peak)
    sf.write(sfx_out, sfx_track, sr)

    # Background Soundtrack & Dynamic Ducking
    if enable_music:
        music_file = custom_music_path or CUSTOM_BG_MUSIC_PATH
        if music_file and os.path.exists(music_file):
            print(f"🎵 Loading custom soundtrack: {music_file}")
            soundtrack, music_sr = sf.read(music_file)
            if len(soundtrack.shape) > 1:
                soundtrack = np.mean(soundtrack, axis=1)
            if music_sr != sr:
                orig_t = np.linspace(0, len(soundtrack) / music_sr, len(soundtrack))
                new_t = np.linspace(0, len(soundtrack) / music_sr, int(len(soundtrack) * sr / music_sr))
                soundtrack = np.interp(new_t, orig_t, soundtrack).astype(np.float32)
            if len(soundtrack) < total_len:
                repeats = int(np.ceil(total_len / len(soundtrack)))
                soundtrack = np.tile(soundtrack, repeats)[:total_len]
            else:
                soundtrack = soundtrack[:total_len]
        else:
            sections = [(td["start"], td.get("role", "stakes")) for td in timing_data]
            print(f"🎹 Composing a per-video score ({total_duration:.2f}s, seed {plan.seed}, domain {domain})...")
            soundtrack = generate_lofi_ambient_soundtrack(
                total_duration, sr=sr, seed=plan.seed, sections=sections, domain=domain
            )

        sf.write(soundtrack_out, soundtrack, sr)

        print(f"🎚️ Applying dynamic audio ducking (Speech: {duck_gain * 100:.0f}%, Pauses: {normal_gain * 100:.0f}%)...")
        master = mix_master_audio(
            narration=narration_audio,
            soundtrack=soundtrack,
            sfx=sfx_track,
            sr=sr,
            duck_gain=duck_gain,
            normal_gain=normal_gain
        )
    else:
        master = narration_audio * 0.95 + sfx_track * 0.75
        peak = np.max(np.abs(master))
        if peak > 0.95:
            master = master * (0.95 / peak)

    # Consistent, voice-forward level across uploads (-14 LUFS, -1 dBFS ceiling).
    try:
        from pipeline.loudness import normalize_loudness, integrated_loudness, TARGET_LUFS
        before = integrated_loudness(master, sr)
        master = normalize_loudness(master, sr, target_lufs=float(os.getenv("MASTER_TARGET_LUFS", TARGET_LUFS)))
        print(f"🔈 Loudness: {before:.1f} LUFS -> {integrated_loudness(master, sr):.1f} LUFS")
    except Exception as e_loud:
        print(f"⚠️ Loudness normalisation skipped: {e_loud}")

    sf.write(master_out, master.astype(np.float32), sr)
    print(f"✅ Master audio mixed with dynamic ducking: {master_out}")

    return {
        "master_audio": master_out,
        "narration_audio": narration_out,
        "soundtrack_audio": soundtrack_out if enable_music else "",
        "sfx_audio": sfx_out,
        "sfx_cues": sfx_cues,
        "srt_file": srt_out,
        "ass_file": ass_out,
        "caption_chunks": caption_chunks,
        "timing_data": timing_data,
        "total_duration": total_duration,
        "prosody_plan": plan.to_dict()
    }
