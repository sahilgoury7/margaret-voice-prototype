"""Lightweight DSP background noise reduction for WAV microphone recordings.

Uses pure NumPy + SciPy so it runs reliably on Python 3.14 with zero ffmpeg dependency:
1. High-pass Butterworth filter (~85 Hz) to cut AC hum, fan rumble, and desk bumps.
2. Adaptive STFT spectral gating (gentle floor) to attenuate stationary room noise
   without creating robotic artifacts.
3. Edge silence trimming and safe peak normalization.
"""

from __future__ import annotations

import io
import logging
import wave

import numpy as np
from scipy.signal import butter, sosfiltfilt, stft, istft

from app.schemas import AudioCleanStats

logger = logging.getLogger(__name__)

_HIGHPASS_HZ = 85.0
_NOISE_FLOOR_PERCENTILE = 15.0
_GATE_STRENGTH = 1.35
_MIN_GAIN_FLOOR = 0.16
_TARGET_PEAK = 0.90
_TRIM_THRESHOLD_FACTOR = 0.035


def _decode_wav(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes into float32 mono samples in [-1, 1] and sample rate."""
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sample_width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    return data, sample_rate


def _encode_wav_int16(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono samples in [-1, 1] to standard 16-bit PCM WAV."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buffer.getvalue()


def _highpass_filter(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Remove low-frequency hum/rumble below 85 Hz."""
    nyquist = 0.5 * sample_rate
    if nyquist <= _HIGHPASS_HZ * 1.5 or samples.size < 64:
        return samples
    sos = butter(4, _HIGHPASS_HZ / nyquist, btype="highpass", output="sos")
    return sosfiltfilt(sos, samples).astype(np.float32)


def _spectral_gate(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
    """Attenuate stationary background noise using soft STFT spectral gating."""
    nperseg = min(512, max(128, int(sample_rate * 0.025)))
    if samples.size < nperseg * 3:
        return samples, 0.0

    _, _, zxx = stft(samples, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
    magnitude = np.abs(zxx)
    frame_energy = np.mean(magnitude, axis=0)
    noise_cutoff = np.percentile(frame_energy, _NOISE_FLOOR_PERCENTILE)
    noise_frames = magnitude[:, frame_energy <= max(noise_cutoff, 1e-7)]

    if noise_frames.shape[1] < 2:
        return samples, 0.0

    noise_profile = np.median(noise_frames, axis=1, keepdims=True)
    threshold = noise_profile * _GATE_STRENGTH
    # Smooth soft gain keeps consonants natural rather than harshly chopped.
    gain = np.clip((magnitude - threshold) / (magnitude + 1e-8), _MIN_GAIN_FLOOR, 1.0)
    gain_smooth = np.copy(gain)
    if gain.shape[1] >= 3:
        gain_smooth[:, 1:-1] = (gain[:, :-2] + gain[:, 1:-1] + gain[:, 2:]) / 3.0

    cleaned_zxx = zxx * gain_smooth
    _, reconstructed = istft(cleaned_zxx, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
    reconstructed = reconstructed[: samples.size].astype(np.float32)

    quiet_before = float(np.sqrt(np.mean(noise_frames**2))) + 1e-8
    cleaned_noise_mag = np.abs(cleaned_zxx)[:, frame_energy <= max(noise_cutoff, 1e-7)]
    quiet_after = float(np.sqrt(np.mean(cleaned_noise_mag**2))) + 1e-8
    reduction_db = max(0.0, float(20.0 * np.log10(quiet_before / quiet_after)))
    return reconstructed, round(reduction_db, 1)


def _trim_silence(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim leading and trailing silence while retaining a 120 ms natural pad."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak < 1e-5:
        return samples
    active = np.where(np.abs(samples) > peak * _TRIM_THRESHOLD_FACTOR)[0]
    if active.size == 0:
        return samples
    pad = int(sample_rate * 0.12)
    start = max(0, int(active[0]) - pad)
    end = min(samples.size, int(active[-1]) + pad)
    return samples[start:end]


def clean_audio_bytes(
    audio_bytes: bytes,
    filename: str = "recording.wav",
    enable_noise_reduction: bool = True,
    silence_rms_threshold: float = 0.008,
) -> tuple[bytes, str, AudioCleanStats]:
    """Run noise reduction on WAV input; safely pass through non-WAV formats."""
    is_wav = audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"
    if not is_wav:
        return (
            audio_bytes,
            filename,
            AudioCleanStats(
                applied=False,
                note="Non-WAV format detected; forwarded directly to noise-robust STT.",
            ),
        )

    try:
        samples, sample_rate = _decode_wav(audio_bytes)
        if samples.size == 0 or sample_rate <= 0:
            return (
                audio_bytes,
                filename,
                AudioCleanStats(applied=False, is_too_quiet=True, note="Empty audio clip."),
            )

        original_duration = round(samples.size / float(sample_rate), 2)
        rms_before = float(np.sqrt(np.mean(samples**2)))
        is_too_quiet = rms_before < silence_rms_threshold

        if not enable_noise_reduction:
            return (
                audio_bytes,
                filename,
                AudioCleanStats(
                    applied=False,
                    original_duration_s=original_duration,
                    cleaned_duration_s=original_duration,
                    rms_before=round(rms_before, 4),
                    rms_after=round(rms_before, 4),
                    is_too_quiet=is_too_quiet,
                    note="Noise reduction toggle is OFF.",
                ),
            )

        filtered = _highpass_filter(samples, sample_rate)
        denoised, reduction_db = _spectral_gate(filtered, sample_rate)
        trimmed = _trim_silence(denoised, sample_rate)

        peak = float(np.max(np.abs(trimmed))) if trimmed.size else 0.0
        # Only normalize if there is genuine speech energy above silence floor.
        if peak > 0.02:
            normalized = trimmed * (_TARGET_PEAK / peak)
        else:
            normalized = trimmed

        rms_after = float(np.sqrt(np.mean(normalized**2))) if normalized.size else 0.0
        cleaned_duration = round(normalized.size / float(sample_rate), 2)
        out_bytes = _encode_wav_int16(normalized, sample_rate)

        # Check quietness against filtered pre-boost energy to catch fan-only clips.
        denoised_rms = float(np.sqrt(np.mean(denoised**2))) if denoised.size else 0.0
        quiet_after_denoise = denoised_rms < (silence_rms_threshold * 0.75)

        return (
            out_bytes,
            "cleaned.wav",
            AudioCleanStats(
                applied=True,
                original_duration_s=original_duration,
                cleaned_duration_s=cleaned_duration,
                rms_before=round(rms_before, 4),
                rms_after=round(rms_after, 4),
                noise_floor_reduction_db=reduction_db,
                is_too_quiet=is_too_quiet and quiet_after_denoise,
                note=f"85Hz high-pass + spectral gating applied ({reduction_db:.1f} dB noise floor cut).",
            ),
        )
    except Exception as exc:
        logger.warning("Audio cleanup skipped due to error: %s", exc)
        return (
            audio_bytes,
            filename,
            AudioCleanStats(
                applied=False,
                note="Audio cleanup skipped; original recording sent to STT.",
            ),
        )
