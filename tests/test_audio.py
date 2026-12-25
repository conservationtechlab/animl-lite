from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile

from animl import audio


def _tone(path: Path, frequency_hz: float = 3000.0, duration_s: float = 2.0, rate: int = 22050,
          amplitude: float = 1.0, channels: int = 1, subtype: str = "PCM_16") -> Path:
    # channel n holds the tone at amplitude / (n + 1), so channels can be told apart
    times = np.arange(int(duration_s * rate)) / rate
    tone = amplitude * np.sin(2 * np.pi * frequency_hz * times)
    # just under full scale, so 16-bit rounding can't clip the peaks
    samples = np.stack([tone * 0.999 / (channel + 1) for channel in range(channels)], axis=1)
    soundfile.write(str(path), samples, rate, subtype=subtype)
    return path


def _noise(path: Path, duration_s: float = 3.0, rate: int = 22050) -> Path:
    # seeded white noise differs everywhere, so misaligned windows show
    noise = np.random.default_rng(3).uniform(-0.5, 0.5, int(duration_s * rate))
    soundfile.write(str(path), noise, rate, subtype="FLOAT")
    return path


def test_audio_info_reads_the_header(tmp_path):
    info = audio.audio_info(_tone(tmp_path / "tone.wav", duration_s=1.5, rate=48000, channels=2))
    assert info == {"duration": 1.5, "sample_rate": 48000, "channels": 2, "frames": 72000, "subtype": "PCM_16"}


def test_24_bit_flac_is_read(tmp_path):
    path = _tone(tmp_path / "tone.flac", subtype="PCM_24", duration_s=0.5)
    samples, rate = audio.read_audio(path)
    assert rate == 22050
    assert len(samples) == 11025
    assert np.max(np.abs(samples)) == pytest.approx(0.999, abs=1e-4)


def test_read_audio_reads_just_the_part_asked_for(tmp_path):
    path = _noise(tmp_path / "noise.wav")
    whole, rate = audio.read_audio(path)
    part, _ = audio.read_audio(path, start_s=1.0, end_s=1.5)
    assert np.array_equal(part, whole[rate:int(1.5 * rate)])


def test_read_audio_picks_the_channel(tmp_path):
    path = _tone(tmp_path / "stereo.wav", channels=2)
    left, _ = audio.read_audio(path, channel=0)
    right, _ = audio.read_audio(path, channel=1)
    assert np.max(np.abs(right)) == pytest.approx(np.max(np.abs(left)) / 2, abs=1e-3)


@pytest.mark.parametrize("kwargs", [{"channel": 2}, {"start_s": -1.0}, {"start_s": 1.5, "end_s": 1.0}])
def test_read_audio_refuses_impossible_requests(tmp_path, kwargs):
    path = _tone(tmp_path / "stereo.wav", channels=2)
    with pytest.raises(ValueError):
        audio.read_audio(path, **kwargs)


@pytest.mark.parametrize(("rate", "expected"), [(22050, 512), (44100, 1024), (48000, 1024), (8000, 256)])
def test_default_n_fft_is_about_23_ms(rate, expected):
    assert audio.default_n_fft(rate) == expected


def test_tone_lands_in_its_frequency_row_at_0_dbfs(tmp_path):
    decibels, _, frequencies_hz = audio.spectrogram(_tone(tmp_path / "tone.wav"), start_s=0.5, end_s=1.5)
    loudest_rows = np.argmax(decibels, axis=0)
    bin_width = frequencies_hz[1]
    assert np.all(np.abs(frequencies_hz[loudest_rows] - 3000.0) <= bin_width / 2)
    assert np.max(decibels) == pytest.approx(0.0, abs=1.5)  # the tone falls between bins, losing up to ~1.4 dB


def test_quieter_tone_is_lower_by_its_amplitude(tmp_path):
    full, _, _ = audio.spectrogram(_tone(tmp_path / "full.wav"), 0.5, 1.0)
    half, _, _ = audio.spectrogram(_tone(tmp_path / "half.wav", amplitude=0.5), 0.5, 1.0)
    assert np.max(full) - np.max(half) == pytest.approx(20 * np.log10(2), abs=0.05)


def test_silence_sits_at_the_floor(tmp_path):
    path = tmp_path / "silence.wav"
    soundfile.write(str(path), np.zeros(22050), 22050)
    decibels, _, _ = audio.spectrogram(path, floor_db=-100.0)
    assert np.all(decibels == -100.0)


def test_part_of_a_file_matches_the_whole(tmp_path):
    path = _noise(tmp_path / "noise.wav")
    whole_decibels, whole_times, _ = audio.spectrogram(path)
    part_decibels, part_times, _ = audio.spectrogram(path, start_s=1.0, end_s=2.0)
    first = np.searchsorted(whole_times, part_times[0])
    assert np.array_equal(whole_times[first:first + len(part_times)], part_times)
    assert np.allclose(whole_decibels[:, first:first + len(part_times)], part_decibels, atol=1e-4)


def test_neighbouring_parts_join_without_a_gap(tmp_path):
    path = _noise(tmp_path / "noise.wav")
    both_decibels, both_times, _ = audio.spectrogram(path, 0.0, 2.0)
    first_decibels, first_times, _ = audio.spectrogram(path, 0.0, 1.0)
    second_decibels, second_times, _ = audio.spectrogram(path, 1.0, 2.0)
    assert np.array_equal(np.concatenate([first_times, second_times]), both_times)
    assert np.allclose(np.concatenate([first_decibels, second_decibels], axis=1), both_decibels, atol=1e-4)


def test_columns_and_rows_follow_the_settings(tmp_path):
    decibels, times_s, frequencies_hz = audio.spectrogram(_tone(tmp_path / "tone.wav"), 0.0, 1.0, n_fft=1024, hop=256)
    assert decibels.shape == (513, len(times_s))
    assert frequencies_hz[-1] == 11025.0
    assert np.allclose(np.diff(times_s), 256 / 22050)


def test_windows_past_the_file_end_are_padded(tmp_path):
    path = _tone(tmp_path / "tone.wav", duration_s=1.0)
    decibels, times_s, _ = audio.spectrogram(path, 0.9, 5.0)
    assert times_s[-1] < 1.0
    assert np.all(np.isfinite(decibels))


@pytest.mark.parametrize("kwargs", [{"start_s": 2.0, "end_s": 1.0}, {"n_fft": -8}, {"channel": 1}])
def test_spectrogram_refuses_impossible_requests(tmp_path, kwargs):
    with pytest.raises(ValueError):
        audio.spectrogram(_tone(tmp_path / "tone.wav"), **kwargs)


def _with_chunks(path, *chunks):
    # appends RIFF chunks after the samples and fixes the RIFF size
    data = path.read_bytes() + b"".join(chunk_id + struct.pack("<I", len(body)) + body + b"\x00" * (len(body) % 2)
                                        for chunk_id, body in chunks)
    path.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])
    return path


def test_wav_text_chunks_reads_guano_and_the_comment(tmp_path):
    info = b"INFO" + b"IART\x0a\x00\x00\x00AudioMoth\x00" + b"ICMT\x05\x00\x00\x00hello\x00"
    # an odd-sized chunk first, so the next is only found by skipping its padding byte
    path = _with_chunks(_tone(tmp_path / "tone.wav", duration_s=0.1), (b"guan", b"Timestamp: xy"), (b"LIST", info))
    assert audio.wav_text_chunks(path) == {"guano": "Timestamp: xy", "comment": "hello"}


def test_wav_text_chunks_of_files_without_them(tmp_path):
    empty = {"guano": None, "comment": None}
    assert audio.wav_text_chunks(_tone(tmp_path / "tone.wav", duration_s=0.1)) == empty
    assert audio.wav_text_chunks(_tone(tmp_path / "tone.flac", duration_s=0.1)) == empty
