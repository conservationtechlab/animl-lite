"""
Audio Functions

Read recordings and compute spectrograms, for display and for sound models.

"""
from pathlib import Path
from typing import Optional, Union

import numpy as np
import soundfile

# file types read here; libsndfile reads more (OGG, MP3), to be added once tried
AUDIO_EXTENSIONS = {".wav", ".flac"}
# values below this are clipped, so silence (or digital zero) has a finite value
DEFAULT_FLOOR_DB = -120.0
# FFT window length default_n_fft aims for: about 23 ms, a common choice for bird song
DEFAULT_WINDOW_S = 0.0232


def audio_info(path: Union[str, Path]) -> dict:
    """
    Read a recording's length, sample rate and channel count without reading its samples.

    Args:
        path (str): the audio file

    Returns:
        info (dict): duration (seconds), sample_rate (samples per second), channels, frames (samples
                     per channel), and subtype (how samples are stored, e.g. "PCM_16" or "FLOAT")

    Raises:
        soundfile.LibsndfileError: if the file can't be read as audio
    """
    info = soundfile.info(str(path))
    return {"duration": info.frames / info.samplerate, "sample_rate": info.samplerate,
            "channels": info.channels, "frames": info.frames, "subtype": info.subtype}


def _read_frames(path: Union[str, Path],
                 first: int,
                 stop: int,
                 channel: int) -> tuple[np.ndarray, int]:
    """
    Read samples first to stop of one channel, with zeros for any part outside the file.

    Args:
        path (str): the audio file
        first (int): index of the first sample wanted; may be negative
        stop (int): index after the last sample wanted; may be past the end
        channel (int): which channel, from 0

    Returns:
        samples (np.ndarray): float32 values between -1 and 1
        sample_rate (int): samples per second

    Raises:
        ValueError: if the file has no such channel
    """
    with soundfile.SoundFile(str(path)) as recording:
        if not 0 <= channel < recording.channels:
            raise ValueError(f"{path} has {recording.channels} channel(s); there is no channel {channel}")
        # only the part inside the file is read; seeking means a long recording is never loaded whole
        start, end = max(first, 0), min(stop, recording.frames)
        samples = np.zeros(max(stop - first, 0), dtype=np.float32)
        if end > start:
            recording.seek(start)
            read = recording.read(end - start, dtype="float32", always_2d=True)[:, channel]
            samples[start - first:start - first + len(read)] = read
        return samples, recording.samplerate


def read_audio(path: Union[str, Path],
               start_s: float = 0.0,
               end_s: Optional[float] = None,
               channel: int = 0) -> tuple[np.ndarray, int]:
    """
    Read part of one channel of a recording, without loading the rest of the file.

    Args:
        path (str): the audio file
        start_s (float): start of the part, in seconds from the start of the file
        end_s (float): end of the part, clipped to the file's end; None for the end of the file
        channel (int): which channel, from 0

    Returns:
        samples (np.ndarray): float32 values between -1 and 1
        sample_rate (int): samples per second

    Raises:
        ValueError: if the part starts before 0 or ends before it starts, or the file has no such channel
    """
    info = audio_info(path)
    end_s = info["duration"] if end_s is None else min(end_s, info["duration"])
    if start_s < 0 or end_s < start_s:
        raise ValueError(f"can't read {start_s} s to {end_s} s of {path}")
    first, stop = round(start_s * info["sample_rate"]), round(end_s * info["sample_rate"])
    return _read_frames(path, first, stop, channel)


def default_n_fft(sample_rate_hz: int) -> int:
    """
    Pick an FFT window length of about 23 ms for a sample rate, as a power of two.

    Args:
        sample_rate_hz (int): the recording's sample rate

    Returns:
        n_fft (int): window length in samples, e.g. 512 at 22,050 Hz and 1024 at 44,100 or 48,000 Hz
    """
    return 2 ** round(np.log2(sample_rate_hz * DEFAULT_WINDOW_S))


def spectrogram(path: Union[str, Path],
                start_s: float = 0.0,
                end_s: Optional[float] = None,
                n_fft: Optional[int] = None,
                hop: Optional[int] = None,
                channel: int = 0,
                floor_db: float = DEFAULT_FLOOR_DB) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the spectrogram of part of a recording, in decibels relative to full scale.

    Columns sit on one grid for the whole file (centres at multiples of hop), and each window reads the
    samples around it even past the part's edges, so spectrograms of neighbouring parts join with no seam.

    Args:
        path (str): the audio file
        start_s (float): start of the part, in seconds from the start of the file
        end_s (float): end of the part, clipped to the file's end; None for the end of the file
        n_fft (int): FFT window length in samples; None for default_n_fft
        hop (int): samples between columns; None for n_fft // 4 (75% overlap)
        channel (int): which channel, from 0
        floor_db (float): lowest value kept; quieter values are raised to it

    Returns:
        decibels (np.ndarray): rows are frequencies (lowest first), columns are times; dBFS, 0 for a
                               full-scale sine; a column for every grid point from start_s up to end_s
        times_s (np.ndarray): centre of each column, in seconds from the start of the file
        frequencies_hz (np.ndarray): centre of each row

    Raises:
        ValueError: if the part starts before 0 or ends before it starts, the settings aren't positive,
                    or the file has no such channel
    """
    info = audio_info(path)
    end_s = info["duration"] if end_s is None else min(end_s, info["duration"])
    if start_s < 0 or end_s < start_s:
        raise ValueError(f"can't compute a spectrogram of {start_s} s to {end_s} s of {path}")
    n_fft = n_fft or default_n_fft(info["sample_rate"])
    hop = hop or n_fft // 4
    if n_fft <= 0 or hop <= 0:
        raise ValueError(f"n_fft and hop must be positive, not {n_fft} and {hop}")

    rate = info["sample_rate"]
    # grid points m * hop with start <= m * hop < end, in samples; ceil keeps the first column inside the part
    first_column = int(np.ceil(start_s * rate / hop))
    stop_column = int(np.ceil(end_s * rate / hop))
    columns = np.arange(first_column, max(stop_column, first_column))
    frequencies = np.fft.rfftfreq(n_fft, 1 / rate)
    if len(columns) == 0:
        return np.empty((len(frequencies), 0), np.float32), np.empty(0), frequencies

    # each window is centred on its grid point, so it reaches half a window before the first and after the last
    first_sample = columns[0] * hop - n_fft // 2
    samples, _ = _read_frames(path, first_sample, columns[-1] * hop - n_fft // 2 + n_fft, channel)
    windows = np.lib.stride_tricks.sliding_window_view(samples, n_fft)[::hop]
    # periodic Hann, the usual window for spectra
    taper = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    magnitude = np.abs(np.fft.rfft(windows * taper, axis=1)).T
    # a full-scale sine peaks at sum(taper) / 2 in its bin, so dividing by that puts it at 0 dB
    with np.errstate(divide="ignore"):
        decibels = 20 * np.log10(magnitude / (taper.sum() / 2))
    decibels = np.maximum(decibels, floor_db).astype(np.float32)
    return decibels, columns * hop / rate, frequencies
