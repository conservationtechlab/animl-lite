from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile
from PIL import Image

from animl.utils import datetime as animl_datetime

AUDIOMOTH_COMMENT = ("Recorded at 21:00:00 24/02/2019 (UTC-5:30) by AudioMoth 24F319055FDF2D5D at medium gain "
                     "while battery was 4.2V and temperature was 21.3C.")
GUANO = "GUANO|Version: 1.0\nMake: Wildlife Acoustics\nTimestamp: 2026-07-01T05:30:00-07:00\n"


def _chunk(chunk_id: bytes, data: bytes) -> bytes:
    # padded to an even length, as RIFF requires
    return chunk_id + struct.pack("<I", len(data)) + data + b"\x00" * (len(data) % 2)


def _wav(path: Path, guano: str | None = None, comment: str | None = None) -> Path:
    # a short silent WAV, with metadata chunks after the samples, where recorders often put them
    soundfile.write(str(path), np.zeros(800, dtype=np.float32), 8000, subtype="PCM_16")
    extra = b""
    if comment is not None:
        extra += _chunk(b"LIST", b"INFO" + _chunk(b"IART", b"AudioMoth\x00") + _chunk(b"ICMT", comment.encode() + b"\x00"))
    if guano is not None:
        extra += _chunk(b"guan", guano.encode())
    data = path.read_bytes() + extra
    # the RIFF size covers everything after its own 8 bytes
    path.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])
    return path


def test_guano_time_keeps_the_clock_time_and_its_offset():
    time = animl_datetime.guano_time(GUANO)
    assert time == {"createdate": "2026-07-01 05:30:00", "time_raw": "2026-07-01T05:30:00-07:00",
                    "time_source": "guano", "time_utc_offset": -420}


def test_guano_time_without_an_offset():
    time = animl_datetime.guano_time("GUANO|Version: 1.0\nTimestamp: 2026-07-01T05:30:00\n")
    assert (time["createdate"], time["time_utc_offset"]) == ("2026-07-01 05:30:00", None)


def test_guano_time_in_utc():
    assert animl_datetime.guano_time("Timestamp: 2026-07-01T12:30:00Z")["time_utc_offset"] == 0


@pytest.mark.parametrize("guano", [None, "", "GUANO|Version: 1.0\nMake: Pettersson\n", "Timestamp: yesterday"])
def test_guano_time_without_a_readable_timestamp(guano):
    assert animl_datetime.guano_time(guano) is None


@pytest.mark.parametrize(("offset", "minutes"), [("", 0), ("+1", 60), ("-5:30", -330), ("+10", 600)])
def test_audiomoth_time_reads_its_offset(offset, minutes):
    time = animl_datetime.audiomoth_time(f"Recorded at 21:00:00 24/02/2019 (UTC{offset}) by AudioMoth 24F3")
    assert (time["createdate"], time["time_utc_offset"], time["time_source"]) == (
        "2019-02-24 21:00:00", minutes, "audiomoth")
    assert time["time_raw"] == f"21:00:00 24/02/2019 (UTC{offset})"


@pytest.mark.parametrize("comment", [None, "", "Recorded by someone", "Recorded at 21:00:00 31/02/2019 (UTC)"])
def test_audiomoth_time_without_a_time(comment):
    assert animl_datetime.audiomoth_time(comment) is None


@pytest.mark.parametrize("filename", ["20260701_053000.WAV", "SMM01234_20260701_053000.wav",
                                      "site 3/20260701_053000_000.flac"])
def test_filename_time_reads_recorder_names(filename):
    assert animl_datetime.filename_time(filename) == {"createdate": "2026-07-01 05:30:00",
                                                       "time_raw": "20260701_053000", "time_source": "filename",
                                                       "time_utc_offset": None}


@pytest.mark.parametrize("filename", ["dawn.wav", "120260701_053000.wav", "20261301_053000.wav"])
def test_filename_time_without_a_time(filename):
    assert animl_datetime.filename_time(filename) is None


def test_audio_time_prefers_guano_then_audiomoth_then_the_name(tmp_path):
    both = _wav(tmp_path / "20200101_000000.wav", guano=GUANO, comment=AUDIOMOTH_COMMENT)
    moth = _wav(tmp_path / "20200101_000001.wav", comment=AUDIOMOTH_COMMENT)
    named = _wav(tmp_path / "20200101_000002.wav")
    assert animl_datetime.audio_time(both)["time_source"] == "guano"
    assert animl_datetime.audio_time(moth)["time_source"] == "audiomoth"
    assert animl_datetime.audio_time(named)["createdate"] == "2020-01-01 00:00:02"


def test_audio_time_without_any_time(tmp_path):
    assert animl_datetime.audio_time(_wav(tmp_path / "dawn.wav")) == animl_datetime.EMPTY_TIME


def test_image_time_prefers_when_the_shot_was_taken(tmp_path):
    exif = Image.Exif()
    exif[0x0132] = "2024:05:06 07:08:09"
    exif.get_ifd(0x8769)[0x9003] = "2024:01:02 03:04:05"
    Image.new("RGB", (4, 4)).save(tmp_path / "a.jpg", exif=exif)
    with Image.open(tmp_path / "a.jpg") as image:
        time = animl_datetime.image_time(image.getexif())
    assert time == {"createdate": "2024:01:02 03:04:05", "time_raw": "2024:01:02 03:04:05", "time_source": "exif",
                    "time_utc_offset": None}


def test_image_time_without_a_time():
    assert animl_datetime.image_time(Image.Exif()) == animl_datetime.EMPTY_TIME


def test_video_time_takes_the_first_tag_found():
    time = animl_datetime.video_time({"EXIF:DateTimeOriginal": "2024:05:06 07:08:09",
                                      "QuickTime:CreateDate": "2024:01:02 03:04:05"})
    assert (time["createdate"], time["time_source"]) == ("2024:01:02 03:04:05", "quicktime")
    assert animl_datetime.video_time({"EXIF:DateTimeOriginal": "2024:05:06 07:08:09"})["time_source"] == "exif"
    assert animl_datetime.video_time({}) == animl_datetime.EMPTY_TIME
