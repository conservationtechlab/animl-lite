from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from animl import detection
from raw_detections import v1000_raw  # tests/ is on the import path


class FakeDetector:
    """ONNX-like MegaDetector v1000 whose raw output gives back fixed boxes in letterboxed 960x960 pixels"""
    model_type = "megadetector"

    def __init__(self, boxes):
        self.boxes = v1000_raw(boxes)

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _names, feed):
        return [np.repeat(self.boxes[np.newaxis], feed["images"].shape[0], axis=0)]


def _image(tmp_path, name="img.jpg", size=(640, 480)):
    path = tmp_path / name
    Image.new("RGB", size, (90, 90, 90)).save(path)
    return str(path)


def _detect(detector, files, **kwargs):
    kwargs = {"num_workers": 0, "quiet": True, **kwargs}
    return detection.detect(detector, files, 960, 960, **kwargs)


class TestInputs:
    BOX = [[300, 300, 700, 700, 0.8, 0]]

    def test_single_path(self, tmp_path):
        """ManifestGenerator isn't subscriptable; a single path raised a TypeError"""
        path = _image(tmp_path)
        (result,), _ = _detect(FakeDetector(self.BOX), path)
        assert result["filepath"] == path
        assert len(result["detections"]) == 1

    def test_list_of_paths(self, tmp_path):
        paths = [_image(tmp_path, "a.jpg"), _image(tmp_path, "b.jpg")]
        results, _ = _detect(FakeDetector(self.BOX), paths)
        assert [r["filepath"] for r in results] == paths

    def test_custom_file_col(self, tmp_path):
        """file_col wasn't passed to ManifestGenerator, which raised for any column but 'filepath'"""
        path = _image(tmp_path)
        (result,), _ = _detect(FakeDetector(self.BOX), pd.DataFrame({"path": [path], "frame": [0]}), file_col="path")
        assert result["filepath"] == path


class TestFailedFiles:
    BOX = [[300, 300, 700, 700, 0.8, 0]]

    def test_detect_returns_failed_files(self, tmp_path):
        path = _image(tmp_path)
        missing = str(tmp_path / "missing.jpg")
        results, failed_files = detection.detect(FakeDetector(self.BOX), [path, missing], 960, 960,
                                                 num_workers=0, quiet=True)
        assert [r["filepath"] for r in results] == [path]
        assert failed_files == [missing]

    def test_parse_detections_accepts_detect_output_and_saves_failed_files(self, tmp_path):
        path = _image(tmp_path)
        missing = str(tmp_path / "missing.jpg")
        out_file = tmp_path / "detections.csv"
        output = detection.detect(FakeDetector(self.BOX), [path, missing], 960, 960, num_workers=0, quiet=True)
        df = detection.parse_detections(output, out_file=str(out_file))
        assert df["filepath"].tolist() == [path]
        assert (tmp_path / "detection_failed_files.txt").read_text().splitlines() == [missing]

    def test_parse_detections_accepts_checkpoint_dict(self, tmp_path):
        path = _image(tmp_path)
        results, _ = detection.detect(FakeDetector(self.BOX), path, 960, 960, num_workers=0, quiet=True)
        assert detection.parse_detections({"images": results})["filepath"].tolist() == [path]

    def test_resume_accepts_detections_key(self, tmp_path, monkeypatch):
        import json
        monkeypatch.setattr("builtins.input", lambda _prompt: "y")  # load the checkpoint
        path = _image(tmp_path)
        checkpoint = tmp_path / "checkpoint.json"
        results, _ = detection.detect(FakeDetector(self.BOX), path, 960, 960, num_workers=0, quiet=True)
        checkpoint.write_text(json.dumps({"detections": results}))
        resumed, failed_files = detection.detect(FakeDetector(self.BOX), [path], 960, 960, num_workers=0,
                                                 quiet=True, checkpoint_path=str(checkpoint))
        assert [r["filepath"] for r in resumed] == [path]
        assert failed_files == []


class TestParseDetectionsEmpty:
    def test_no_images(self):
        """An empty list (e.g. every image unreadable) used to raise an AssertionError"""
        df = detection.parse_detections([])
        assert df.empty
        assert {"filepath", "frame", "category_label", "conf", "bbox_x"}.issubset(df.columns)
        assert detection.get_animals(df).empty
        assert detection.get_empty(df).empty

    def test_no_images_merged_onto_manifest(self):
        manifest = pd.DataFrame({"filepath": ["a.jpg", "b.jpg"], "frame": [0, 0]})
        df = detection.parse_detections(([], ["a.jpg", "b.jpg"]), manifest=manifest)
        assert df["filepath"].tolist() == ["a.jpg", "b.jpg"]
        assert df["conf"].isna().all()

    def test_score_columns(self):
        assert {"score", "clarity"}.issubset(detection.parse_detections([], score=True).columns)

    def test_detections_unchanged(self):
        frames = [{"filepath": "a.jpg", "frame": 0, "max_detection_conf": 0.9,
                   "detections": [{"category": 1, "category_label": "animal", "conf": 0.9,
                                   "bbox_x": 0.1, "bbox_y": 0.2, "bbox_w": 0.3, "bbox_h": 0.4}]},
                  {"filepath": "b.jpg", "frame": 0, "max_detection_conf": None, "category": 0,
                   "category_label": "empty", "detections": []}]
        df = detection.parse_detections(frames)
        assert df[["filepath", "category_label", "bbox_w"]].values.tolist()[0] == ["a.jpg", "animal", 0.3]
        assert df["category_label"].tolist() == ["animal", "empty"]


def _convert(raw, model_type, conf=0.1):
    """Run raw output for a batch through _convert_detections on 960x960 inputs, without letterboxing"""
    n = raw.shape[0] if raw.ndim == 3 else 1
    batch = (np.zeros((n, 3, 960, 960), np.float32), ["img.jpg"] * n, [0] * n, np.array([[960, 960]] * n))
    return detection._convert_detections(raw, batch, letterbox=False, confidence_threshold=conf,
                                         model_type=model_type)


def _v5_raw(boxes, n_classes=3, n_anchors=32):
    """Raw MegaDetector v5 output for one image, [n_anchors, 5 + n_classes], from (x1, y1, x2, y2, conf, class)"""
    out = np.zeros((n_anchors, 5 + n_classes), np.float32)
    for anchor, (x1, y1, x2, y2, conf, cls) in enumerate(boxes):
        out[anchor, :5] = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 1.0
        out[anchor, 5 + int(cls)] = conf
    return out


BOX = [96, 192, 480, 576, 0.9, 0]  # one animal, in model-input pixels


class TestModelTypes:
    def test_megadetector_means_v1000(self):
        raw = v1000_raw([BOX])[np.newaxis]
        assert _convert(raw, "megadetector") == _convert(raw, "megadetector_v1000")
        assert _convert(raw, "megadetector")[0]["detections"][0]["category"] == 1  # animal

    def test_v5_raw_output_gets_nms(self):
        (result,) = _convert(_v5_raw([BOX, [100, 196, 484, 580, 0.8, 0]])[np.newaxis], "megadetector_v5a")
        # the second box overlaps the first, so NMS keeps only the first
        assert [det["category"] for det in result["detections"]] == [1]
        # float32 output, so compare loosely
        assert result["detections"][0]["conf"] == pytest.approx(0.9)
        assert result["detections"][0]["bbox_x"] == pytest.approx(0.1)

    def test_yolo_keeps_its_own_class_numbers(self):
        (result,) = _convert(v1000_raw([BOX])[np.newaxis], "yolo")
        assert result["detections"][0]["category"] == 0

    def test_unknown_type_is_refused(self):
        # an unknown type used to pass raw output through as if it were finished boxes
        with pytest.raises(ValueError, match="Unsupported detector model type 'mdv5'"):
            _convert(v1000_raw([BOX])[np.newaxis], "mdv5")


class TestExportedWithNms:
    def test_flat_v5_output_is_refused(self):
        # an export with NMS built in can give one row per box with no image index
        with pytest.raises(ValueError, match="NMS built in"):
            _convert(np.array([BOX], np.float32), "megadetector_v5")

    def test_v1000_file_given_as_v5_is_refused(self):
        with pytest.raises(ValueError, match="Check the detector model type"):
            _convert(v1000_raw([BOX])[np.newaxis], "megadetector_v5")

    def test_flat_v1000_output_is_refused(self):
        # used to fail with an IndexError on shape[2]
        with pytest.raises(ValueError, match="NMS built in"):
            _convert(np.array([BOX], np.float32), "megadetector_v1000")
