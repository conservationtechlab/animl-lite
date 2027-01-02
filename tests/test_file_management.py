from __future__ import annotations

import logging
import os
import shutil
import struct
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import soundfile
from PIL import Image

from animl import file_management
from animl.generator import ManifestGenerator


def test_valid_extensions_contains_expected_types():
    assert ".jpg" in file_management.IMAGE_EXTENSIONS
    assert ".mp4" in file_management.VIDEO_EXTENSIONS
    assert file_management.IMAGE_EXTENSIONS.issubset(file_management.VALID_EXTENSIONS)
    assert file_management.VIDEO_EXTENSIONS.issubset(file_management.VALID_EXTENSIONS)
    assert {".wav", ".flac"}.issubset(file_management.VALID_EXTENSIONS)


def test_build_file_manifest_finds_supported_files(image_dir: Path):
    manifest = file_management.build_file_manifest(image_dir, exif=False)
    assert not manifest.empty
    assert set(manifest["extension"]).issubset(file_management.VALID_EXTENSIONS)
    assert "notes.txt" not in manifest["filename"].tolist()


def test_build_file_manifest_nonrecursive_depth0(image_dir: Path):
    top_image = image_dir / "top.jpg"
    top_image.write_bytes(b"fake")
    manifest = file_management.build_file_manifest(image_dir, exif=False, recursive=False)
    assert len(manifest) == 1
    assert manifest.iloc[0]["filename"] == "top.jpg"


def test_build_file_manifest_missing_dir_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        file_management.build_file_manifest(tmp_path / "missing", exif=False)


def test_build_file_manifest_station_deployment_columns(image_dir: Path):
    manifest = file_management.build_file_manifest(
        image_dir,
        exif=False,
        station_depth=1,
        deployment_depth=2,
    )
    assert "station" in manifest.columns
    assert "deployment" in manifest.columns
    assert set(manifest["station"].dropna()) == {"station_a", "station_b"}


@pytest.mark.parametrize("depth_key", ["station_depth", "deployment_depth"])
def test_build_file_manifest_depth_validation_for_nonrecursive(image_dir: Path, depth_key: str):
    (image_dir / "top.jpg").write_text("x")
    kwargs = {"exif": False, "recursive": False, depth_key: 1}
    with pytest.raises(ValueError):
        file_management.build_file_manifest(image_dir, **kwargs)


def _jpeg_with_times(path: Path, modified: str | None, original: str | None) -> None:
    exif = Image.Exif()
    if modified is not None:
        exif[0x0132] = modified  # DateTime
    if original is not None:
        exif.get_ifd(0x8769)[0x9003] = original  # DateTimeOriginal, in the Exif sub-IFD
    Image.new("RGB", (8, 6)).save(path, exif=exif)


def test_build_file_manifest_prefers_datetimeoriginal(tmp_path: Path):
    # an edited image keeps its capture time in DateTimeOriginal while DateTime moves on
    _jpeg_with_times(tmp_path / "edited.jpg", modified="2026:03:01 09:00:00", original="2025:06:01 12:30:00")
    manifest = file_management.build_file_manifest(tmp_path, exif=True)
    assert manifest.iloc[0]["datetime"] == "2025-06-01 12:30:00"
    assert (manifest.iloc[0]["width"], manifest.iloc[0]["height"]) == (8, 6)


def test_build_file_manifest_falls_back_to_datetime(tmp_path: Path):
    _jpeg_with_times(tmp_path / "old.jpg", modified="2024:01:02 03:04:05", original=None)
    manifest = file_management.build_file_manifest(tmp_path, exif=True)
    assert manifest.iloc[0]["datetime"] == "2024-01-02 03:04:05"


def test_build_file_manifest_keeps_the_raw_time_and_its_source(tmp_path: Path):
    _jpeg_with_times(tmp_path / "a.jpg", modified=None, original="2025:06:01 12:30:00")
    row = file_management.build_file_manifest(tmp_path, exif=True).iloc[0]
    assert row["time_raw"] == "2025:06:01 12:30:00"
    assert row["time_source"] == "exif"
    assert row["createdate"] == "2025-06-01 12:30:00"


def test_build_file_manifest_without_a_time_uses_the_file_date(tmp_path: Path):
    _jpeg_with_times(tmp_path / "a.jpg", modified=None, original=None)
    modified = datetime(2024, 3, 1, 8, 0, tzinfo=timezone.utc)
    os.utime(tmp_path / "a.jpg", (modified.timestamp(), modified.timestamp()))
    row = file_management.build_file_manifest(tmp_path, exif=True, data_timezone="Africa/Nairobi").iloc[0]
    assert row["time_source"] == "file_modified"
    assert pd.isna(row["time_raw"]) and pd.isna(row["createdate"])
    assert row["filemodified_utc"] == pd.Timestamp(modified)
    # the older string column stays in data_timezone, three hours ahead of UTC
    assert row["filemodifydate"] == "2024-03-01 11:00:00"
    assert row["datetime"] == row["filemodifydate"]


def test_build_file_manifest_unreadable_time_counts_as_none(tmp_path: Path):
    _jpeg_with_times(tmp_path / "a.jpg", modified=None, original="0000:00:00 00:00:00")
    row = file_management.build_file_manifest(tmp_path, exif=True).iloc[0]
    assert row["time_source"] == "file_modified"
    assert pd.isna(row["time_raw"])


def test_build_file_manifest_skips_macos_metadata_files(tmp_path: Path):
    _jpeg_with_times(tmp_path / "a.jpg", modified=None, original=None)
    (tmp_path / "._a.jpg").write_bytes(b"\x00\x05\x16\x07")
    manifest, skipped = file_management.build_file_manifest(tmp_path, exif=True, return_skipped=True)
    assert manifest["filename"].tolist() == ["a.jpg"]
    # not an error worth reporting
    assert skipped.empty


def test_build_file_manifest_reports_skipped_files(tmp_path: Path, caplog):
    _jpeg_with_times(tmp_path / "good.jpg", modified=None, original=None)
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    with caplog.at_level(logging.WARNING, logger="animl.file_management"):
        manifest, skipped = file_management.build_file_manifest(tmp_path, exif=True, return_skipped=True)
    assert manifest["filename"].tolist() == ["good.jpg"]
    assert skipped["filepath"].tolist() == [str(tmp_path / "broken.jpg")]
    assert skipped.iloc[0]["error"]
    assert "broken.jpg" in caplog.text


def test_build_file_manifest_reports_progress_for_each_stage(tmp_path: Path):
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        _jpeg_with_times(tmp_path / name, modified=None, original=None)
    (tmp_path / "notes.txt").write_text("not media")
    calls = []
    file_management.build_file_manifest(tmp_path, exif=True, progress=calls.append)
    # listing knows no total; reading knows it from the start
    Progress = file_management.ManifestProgress
    assert calls == [Progress("listing", 0), Progress("listing", 3), Progress("reading", 0, 3), Progress("reading", 3, 3)]


def test_build_file_manifest_reports_progress_every_so_many_files(tmp_path: Path, monkeypatch):
    for index in range(5):
        _jpeg_with_times(tmp_path / f"{index}.jpg", modified=None, original=None)
    monkeypatch.setattr(file_management, "PROGRESS_EVERY_FILES", 2)
    calls = []
    file_management.build_file_manifest(tmp_path, exif=True, progress=calls.append)
    assert [(call.stage, call.files_done) for call in calls] == [
        ("listing", 0), ("listing", 2), ("listing", 4), ("listing", 5),
        ("reading", 0), ("reading", 2), ("reading", 4), ("reading", 5)]


def test_build_file_manifest_without_exif_only_lists(tmp_path: Path):
    _jpeg_with_times(tmp_path / "a.jpg", modified=None, original=None)
    calls = []
    file_management.build_file_manifest(tmp_path, exif=False, progress=calls.append)
    assert {call.stage for call in calls} == {"listing"}


def test_build_file_manifest_uses_a_given_file_list(tmp_path: Path):
    for station in ("north", "south"):
        (tmp_path / station).mkdir()
        _jpeg_with_times(tmp_path / station / "a.jpg", modified=None, original=None)
    (tmp_path / "north" / "notes.txt").write_text("not media")
    calls = []
    manifest = file_management.build_file_manifest(
        tmp_path, exif=True, station_depth=1, progress=calls.append,
        file_list=[tmp_path / "north" / "a.jpg", tmp_path / "north" / "notes.txt"])
    # only the listed media; the south file is left out, and the depth still counts from image_dir
    assert manifest["filepath"].tolist() == [str(tmp_path / "north" / "a.jpg")]
    assert manifest["station"].tolist() == ["north"]
    # no walk, so no listing stage
    Progress = file_management.ManifestProgress
    assert calls == [Progress("reading", 0, 1), Progress("reading", 1, 1)]


def test_build_file_manifest_returns_only_the_manifest_by_default(tmp_path: Path):
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    assert isinstance(file_management.build_file_manifest(tmp_path, exif=True), pd.DataFrame)


def test_build_file_manifest_reads_video_details(tmp_path: Path):
    from unittest.mock import patch

    _write_video(tmp_path / "clip.mp4")
    metadata = {"QuickTime:CreateDate": "2024:01:02 03:04:05", "QuickTime:Duration": 12.5,
                "QuickTime:VideoFrameRate": 30, "QuickTime:CompressorID": "avc1"}
    with patch("animl.file_management.exiftool.ExifToolHelper") as helper:
        helper.return_value.get_metadata.return_value = [metadata]
        helper.return_value.running = True
        row = file_management.build_file_manifest(tmp_path, exif=True).iloc[0]
    assert (row["width"], row["height"]) == (16, 16)
    # what the file states beats OpenCV's estimates
    assert (row["duration"], row["frame_rate"], row["codec"]) == (12.5, 30, "avc1")
    assert (row["time_raw"], row["time_source"]) == ("2024:01:02 03:04:05", "quicktime")
    assert row["createdate"] == "2024-01-02 03:04:05"


def test_build_file_manifest_images_have_no_video_details(tmp_path: Path):
    _jpeg_with_times(tmp_path / "a.jpg", modified=None, original=None)
    row = file_management.build_file_manifest(tmp_path, exif=True).iloc[0]
    assert pd.isna(row["duration"]) and pd.isna(row["frame_rate"]) and pd.isna(row["codec"])


def test_build_file_manifest_reads_audio_details(tmp_path: Path):
    samples = np.zeros((72000, 2), dtype=np.float32)
    soundfile.write(str(tmp_path / "dawn.wav"), samples, 48000, subtype="PCM_24")
    soundfile.write(str(tmp_path / "dusk.flac"), samples[:, 0], 22050, subtype="PCM_16")
    rows = file_management.build_file_manifest(tmp_path, exif=True).set_index("filename")
    dawn, dusk = rows.loc["dawn.wav"], rows.loc["dusk.flac"]
    assert (dawn["duration"], dawn["sample_rate"], dawn["channels"], dawn["codec"]) == (1.5, 48000, 2, "PCM_24")
    assert (dusk["sample_rate"], dusk["channels"], dusk["codec"]) == (22050, 1, "PCM_16")
    assert dusk["duration"] == pytest.approx(72000 / 22050)
    # no picture, and no recording time read yet, so dated by the file
    assert pd.isna(dawn["width"]) and pd.isna(dawn["frame_rate"])
    assert dawn["time_source"] == "file_modified"
    assert dawn["datetime"] == dawn["filemodifydate"]


def test_build_file_manifest_reads_recording_times(tmp_path: Path):
    soundfile.write(str(tmp_path / "20260701_053000.wav"), np.zeros(800, dtype=np.float32), 8000)
    moth = tmp_path / "moth.wav"
    soundfile.write(str(moth), np.zeros(800, dtype=np.float32), 8000)
    comment = b"Recorded at 21:00:00 24/02/2019 (UTC+1) by AudioMoth\x00"
    info = b"INFO" + b"ICMT" + struct.pack("<I", len(comment)) + comment
    data = moth.read_bytes() + b"LIST" + struct.pack("<I", len(info)) + info
    moth.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])
    rows = file_management.build_file_manifest(tmp_path, exif=True).set_index("filename")
    named, stated = rows.loc["20260701_053000.wav"], rows.loc["moth.wav"]
    assert (named["createdate"], named["time_source"], named["datetime"]) == (
        "2026-07-01 05:30:00", "filename", "2026-07-01 05:30:00")
    assert pd.isna(named["time_utc_offset"])
    assert (stated["createdate"], stated["time_source"], stated["time_utc_offset"]) == (
        "2019-02-24 21:00:00", "audiomoth", 60)


def test_build_file_manifest_skips_unreadable_audio(tmp_path: Path):
    (tmp_path / "broken.wav").write_bytes(b"RIFF not really")
    manifest, skipped = file_management.build_file_manifest(tmp_path, exif=True, return_skipped=True)
    assert manifest.empty
    assert skipped["filepath"].tolist() == [str(tmp_path / "broken.wav")]


def test_build_file_manifest_images_have_no_audio_details(tmp_path: Path):
    _jpeg_with_times(tmp_path / "a.jpg", modified=None, original=None)
    row = file_management.build_file_manifest(tmp_path, exif=True).iloc[0]
    assert pd.isna(row["sample_rate"]) and pd.isna(row["channels"])


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (16, 16))
    for _ in range(3):
        writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.release()


def test_build_file_manifest_uses_the_given_exiftool(tmp_path: Path, caplog):
    # a wrong path is tried, so the video falls back to its file date and the path is named in the message
    _write_video(tmp_path / "clip.mp4")
    missing = str(tmp_path / "no-such-exiftool.exe")
    with caplog.at_level(logging.WARNING, logger="animl.file_management"):
        manifest = file_management.build_file_manifest(tmp_path, exif=True, exiftool_path=missing)
    assert "no-such-exiftool" in caplog.text
    assert manifest.iloc[0]["time_source"] == "file_modified"
    assert manifest.iloc[0]["datetime"] == manifest.iloc[0]["filemodifydate"]


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not installed")
def test_build_file_manifest_runs_exiftool_from_its_path(tmp_path: Path, caplog):
    _write_video(tmp_path / "clip.mp4")
    with caplog.at_level(logging.WARNING, logger="animl.file_management"):
        manifest = file_management.build_file_manifest(tmp_path, exif=True, exiftool_path=shutil.which("exiftool"))
    assert "exiftool" not in caplog.text
    # OpenCV writes a zero QuickTime date, which counts as no time rather than year 0
    assert manifest.iloc[0]["time_source"] == "file_modified"
    assert manifest.iloc[0]["duration"] == pytest.approx(0.6, abs=0.05)


def test_build_file_manifest_empty_dir_returns_empty_dataframe(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    manifest = file_management.build_file_manifest(empty, exif=False)
    assert isinstance(manifest, pd.DataFrame)
    assert manifest.empty


def test_working_directory_creates_expected_paths(tmp_path: Path):
    wd = file_management.WorkingDirectory(tmp_path)
    assert wd.basedir.is_dir()
    assert wd.filemanifest.name == "FileManifest.csv"
    assert wd.results.name == "Results.csv"


def test_working_directory_activate_dirs(tmp_path: Path):
    wd = file_management.WorkingDirectory(tmp_path)
    wd.activate_linkdir()
    wd.activate_visdir()
    assert wd.linkdir.is_dir()
    assert wd.visdir.is_dir()


def test_working_directory_missing_root_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        file_management.WorkingDirectory(tmp_path / "nope")


def test_save_and_load_data_roundtrip(tmp_path: Path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    out = tmp_path / "out.csv"
    file_management.save_data(df, out, prompt=False)
    loaded = file_management.load_data(out)
    pd.testing.assert_frame_equal(loaded, df)


def test_load_data_requires_csv(tmp_path: Path):
    file = tmp_path / "data.txt"
    file.write_text("x")
    with pytest.raises(AssertionError):
        file_management.load_data(file)


def test_save_and_load_json_roundtrip(tmp_path: Path):
    payload = {"a": 1, "b": [1, 2]}
    out = tmp_path / "out.json"
    file_management.save_json(payload, out, prompt=False)
    loaded = file_management.load_json(out)
    assert loaded == payload


def test_load_json_requires_json(tmp_path: Path):
    file = tmp_path / "x.csv"
    file.write_text("a,b\n1,2")
    with pytest.raises(AssertionError):
        file_management.load_json(file)


@pytest.mark.parametrize("suffix", [".yaml", ".yml"])
def test_save_and_load_yaml_roundtrip(tmp_path: Path, suffix: str):
    payload = {"name": "animl", "n": 2}
    out = tmp_path / f"out{suffix}"
    file_management.save_yaml(payload, out, prompt=False)
    loaded = file_management.load_yaml(out)
    assert loaded == payload


def test_load_yaml_requires_yaml(tmp_path: Path):
    file = tmp_path / "x.txt"
    file.write_text("name: animl")
    with pytest.raises(AssertionError):
        file_management.load_yaml(file)


@pytest.mark.parametrize(
    "response,expected",
    [
        ("y", True),
        ("n", False),
        ("invalid", False),
    ],
)
def test_check_file_prompt_responses(monkeypatch, tmp_path: Path, response: str, expected: bool):
    f = tmp_path / "file.csv"
    f.write_text("a,b\n1,2")
    monkeypatch.setattr("builtins.input", lambda _prompt: response)
    assert file_management.check_file(f, output_type="Manifest") is expected


def test_check_file_false_when_missing(tmp_path: Path):
    assert file_management.check_file(tmp_path / "missing.csv") is False


def test_class_list_to_dict_happy_path():
    df = pd.DataFrame({"id": [1, 2], "class": ["jaguar", "ocelot"]})
    out = file_management.class_list_to_dict(df)
    assert out == {1: "jaguar", 2: "ocelot"}


def test_class_list_to_dict_missing_columns_raises():
    df = pd.DataFrame({"x": [1]})
    with pytest.raises(ValueError):
        file_management.class_list_to_dict(df)


def test_active_times_groups_by_deployment(tmp_path: Path):
    p1 = tmp_path / "c1" / "a.jpg"
    p1.parent.mkdir(parents=True)
    p1.write_text("x")
    p2 = tmp_path / "c1" / "b.jpg"
    p2.write_text("x")
    manifest = pd.DataFrame(
        {
            "filepath": [str(p1), str(p2)],
            "datetime": ["2026-01-01 00:00:00", "2026-01-01 00:01:00"],
            "deployment": ["c1", "c1"],
        }
    )
    times = file_management.active_times(manifest)
    assert ("datetime", "min") in times.columns
    assert ("datetime", "max") in times.columns


def test_active_times_adds_timestamp_when_missing(tmp_path: Path):
    p = tmp_path / "camx" / "a.jpg"
    p.parent.mkdir(parents=True)
    p.write_text("x")
    manifest = pd.DataFrame({"filepath": [str(p)]})
    times = file_management.active_times(manifest, deployment_depth=0)
    assert len(times) == 1


def test_active_times_validates_manifest_type():
    with pytest.raises(ValueError):
        file_management.active_times(["not", "df"])


def test_sequence_calculation_assigns_sequences():
    manifest = pd.DataFrame(
        {
            "filepath": ["a.jpg", "b.jpg", "c.jpg"],
            "station": ["s1", "s1", "s1"],
            "datetime": ["2026-01-01 00:00:00", "2026-01-01 00:00:30", "2026-01-01 00:03:00"],
        }
    )
    out = file_management.sequence_calculation(manifest, station_col="station", maxdiff=60)
    assert out["sequence"].tolist() == [0.0, 0.0, 1.0]


@pytest.mark.parametrize(
    "station_col,maxdiff,exc",
    [
        ("", 60, Exception),
        ("station", -1, Exception),
    ],
)
def test_sequence_calculation_input_validation(station_col, maxdiff, exc):
    manifest = pd.DataFrame({"filepath": ["a.jpg"], "station": ["s"], "datetime": ["2026-01-01 00:00:00"]})
    with pytest.raises(exc):
        file_management.sequence_calculation(manifest, station_col=station_col, maxdiff=maxdiff)


def test_manifest_generator_len_and_batches(tmp_path: Path):
    """Test that ManifestGenerator correctly reports batch count and yields batches."""
    img = tmp_path / "img.jpg"
    from PIL import Image

    Image.new("RGB", (20, 10), color=(100, 50, 10)).save(img)
    df = pd.DataFrame({"filepath": [str(img)]})
    gen = ManifestGenerator(df, crop=False, resize_height=16, resize_width=16, batch_size=1)
    
    # __len__ returns number of batches
    assert len(gen) == 1
    
    # Iterate and get first batch
    batch, failed = next(iter(gen))
    assert batch is not None
    assert failed == []
    
    batch_images, batch_filepaths, batch_frames, batch_hw, batch_rows = batch
    assert batch_images.shape == (1, 3, 16, 16)  # (B, C, H, W)
    assert batch_filepaths == [str(img)]
    assert batch_frames[0] == 0
    assert batch_hw[0].tolist() == [10, 20]  # [height, width]


def test_manifest_generator_requires_bbox_when_crop_true(tmp_path: Path):
    """Test that cropping without bbox columns disables cropping instead of raising."""
    img = tmp_path / "img.jpg"
    from PIL import Image

    Image.new("RGB", (20, 10), color=(0, 0, 0)).save(img)
    df = pd.DataFrame({"filepath": [str(img)]})
    
    # Should not raise; instead it disables cropping and prints a message
    gen = ManifestGenerator(df, resize_height=16, resize_width=16, crop=True)
    assert gen.crop is False


def test_manifest_generator_invalid_crop_coord(tmp_path: Path):
    """Test that invalid crop_coord raises ValueError."""
    img = tmp_path / "img.jpg"
    from PIL import Image

    Image.new("RGB", (20, 10), color=(0, 0, 0)).save(img)
    df = pd.DataFrame({
        "filepath": [str(img)], 
        "bbox_x": [0], 
        "bbox_y": [0], 
        "bbox_w": [1], 
        "bbox_h": [1]
    })
    
    with pytest.raises(ValueError, match="crop_coord must be 'relative' or 'absolute'"):
        ManifestGenerator(df, resize_height=16, resize_width=16, crop=True, crop_coord="bad")


def test_manifest_dataloader_yields_batches(tmp_path: Path):
    """Test that ManifestGenerator yields properly formatted batches."""
    img = tmp_path / "img.jpg"
    from PIL import Image

    Image.new("RGB", (20, 10), color=(0, 0, 0)).save(img)
    df = pd.DataFrame({"filepath": [str(img)]})
    loader = ManifestGenerator(df, crop=False, resize_height=8, resize_width=8, batch_size=1)
    
    batch, _ = next(iter(loader))
    batch_images, batch_filepaths, batch_frames, batch_hw, _ = batch
    
    assert batch_images.shape == (1, 3, 8, 8)  # (B, C, H, W)
    assert batch_filepaths == [str(img)]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_manifest_generator_reports_failed_rows(tmp_path: Path, num_workers):
    """A manifest row that can't be loaded should be reported by its position."""
    from PIL import Image

    img = tmp_path / "img.jpg"
    Image.new("RGB", (20, 10), color=(0, 0, 0)).save(img)
    df = pd.DataFrame({"filepath": [str(img), str(tmp_path / "missing.jpg"), str(img)]})
    gen = ManifestGenerator(df, crop=False, resize_height=8, resize_width=8, batch_size=3,
                            num_workers=num_workers)

    batch, failed = next(iter(gen))
    assert failed == [1]
    assert batch[-1].tolist() == [0, 2]


def test_manifest_generator_yields_batch_where_all_failed(tmp_path: Path):
    """A batch where nothing loads is still yielded, so its failed rows are reported."""
    df = pd.DataFrame({"filepath": [str(tmp_path / "missing.jpg")]})
    gen = ManifestGenerator(df, crop=False, resize_height=8, resize_width=8, batch_size=1, num_workers=0)

    assert list(gen) == [(None, [0])]


def test_save_and_load_failed_rows(tmp_path: Path):
    manifest = pd.DataFrame({"filepath": ["a.mp4", "a.mp4", "b.jpg"], "frame": [0, 5, 0]})
    out_file = tmp_path / "failed.txt"
    file_management.save_failed_rows(manifest, [1, 2], out_file)
    assert file_management.load_failed_rows(out_file) == [1, 2]
    saved = pd.read_csv(out_file)
    assert saved.iloc[0].to_dict() == {"row": 1, "filepath": "a.mp4", "frame": 5}


def test_save_failed_rows_none_failed_removes_old_file(tmp_path: Path):
    manifest = pd.DataFrame({"filepath": ["a.jpg"], "frame": [0]})
    out_file = tmp_path / "failed.txt"
    file_management.save_failed_rows(manifest, [0], out_file)
    file_management.save_failed_rows(manifest, [], out_file)
    assert not out_file.exists()
    assert file_management.load_failed_rows(out_file) == []


def _write_videos(directory: Path, names):
    import cv2
    import numpy as np

    for name in names:
        writer = cv2.VideoWriter(str(directory / name), cv2.VideoWriter_fourcc(*"mp4v"), 5, (16, 16))
        for _ in range(3):
            writer.write(np.zeros((16, 16, 3), np.uint8))
        writer.release()


def test_build_file_manifest_videos_share_one_exiftool_process(tmp_path: Path):
    from unittest.mock import patch

    _write_videos(tmp_path, ["v1.mp4", "v2.mp4", "v3.mp4"])
    with patch("animl.file_management.exiftool.ExifToolHelper") as helper:
        helper.return_value.get_metadata.return_value = [{"QuickTime:CreateDate": "2024:01:02 03:04:05"}]
        helper.return_value.running = True
        result = file_management.build_file_manifest(str(tmp_path), exif=True)
    helper.assert_called_once()
    assert helper.return_value.get_metadata.call_count == 3
    helper.return_value.terminate.assert_called_once()
    assert (result["createdate"] == "2024-01-02 03:04:05").all()


def test_build_file_manifest_missing_exiftool_warns_once(tmp_path: Path, caplog):
    from unittest.mock import patch

    _write_videos(tmp_path, ["v1.mp4", "v2.mp4"])
    with patch("animl.file_management.exiftool.ExifToolHelper", side_effect=FileNotFoundError("exiftool")) as helper:
        with caplog.at_level(logging.WARNING, logger="animl.file_management"):
            result = file_management.build_file_manifest(str(tmp_path), exif=True)
    helper.assert_called_once()
    assert caplog.text.count("exiftool could not be run") == 1
    assert len(result) == 2
    # OpenCV's details are kept without exiftool
    assert (result["frame_rate"] == 5).all() and result["duration"].tolist() == pytest.approx([0.6, 0.6])
    assert result["codec"].notna().all()
    assert result["datetime"].notna().all()


def test_build_file_manifest_unreadable_video_keeps_exiftool_for_the_rest(tmp_path: Path):
    from unittest.mock import patch

    _write_videos(tmp_path, ["v1.mp4", "v2.mp4"])

    def get_metadata(filepath):
        # by name, as files are read in directory order, which differs between systems
        if Path(filepath).name == "v1.mp4":
            raise Exception("bad file")
        return [{"QuickTime:CreateDate": "2024:01:02 03:04:05"}]

    with patch("animl.file_management.exiftool.ExifToolHelper") as helper:
        helper.return_value.running = True
        helper.return_value.get_metadata.side_effect = get_metadata
        result = file_management.build_file_manifest(str(tmp_path), exif=True)
    helper.assert_called_once()
    assert helper.return_value.get_metadata.call_count == 2
    assert result.sort_values("filepath")["createdate"].notna().tolist() == [False, True]


def test_build_file_manifest_should_cancel_while_listing(image_dir: Path, tmp_path: Path):
    from animl.streaming import Cancelled

    out_file = tmp_path / "manifest.csv"
    with pytest.raises(Cancelled) as info:
        file_management.build_file_manifest(image_dir, exif=False, out_file=str(out_file),
                                            should_cancel=lambda: True)
    assert info.value.partial is None
    assert not out_file.exists()


def test_build_file_manifest_should_cancel_while_reading_exif(tmp_path: Path):
    from unittest.mock import patch
    from animl.streaming import Cancelled

    _write_videos(tmp_path, ["v1.mp4", "v2.mp4", "v3.mp4"])
    calls = []

    def should_cancel():
        # 3 checks while listing, then cancel before the second file's exif is read
        calls.append(None)
        return len(calls) > 4

    with patch("animl.file_management.exiftool.ExifToolHelper") as helper:
        helper.return_value.get_metadata.return_value = [{}]
        helper.return_value.running = True
        with pytest.raises(Cancelled):
            file_management.build_file_manifest(str(tmp_path), exif=True, should_cancel=should_cancel)
    assert helper.return_value.get_metadata.call_count == 1
    helper.return_value.terminate.assert_called_once()
