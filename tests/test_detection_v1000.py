"""
MegaDetector v1000 post-processing: the model is exported without NMS, so
animl runs NMS itself on the raw [batch, 4 + n_classes, anchors] output.

The real-model test is skipped when tests/fixtures/md_v1000.0.0-sorrel.onnx
(gitignored) or a real onnxruntime install is not available.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from animl import detection

FIXTURES = Path(__file__).parent / "fixtures"
SORREL = FIXTURES / "md_v1000.0.0-sorrel.onnx"
N_ANCHORS = 50


def _raw(boxes, n_classes=3):
    """Raw output for one image: [4 + n_classes, N_ANCHORS] from (cx, cy, w, h, class, score) tuples"""
    out = np.zeros((4 + n_classes, N_ANCHORS), np.float32)
    for a, (cx, cy, w, h, cls, score) in enumerate(boxes):
        out[:4, a] = cx, cy, w, h
        out[4 + cls, a] = score
    return out


class FakeV1000:
    """ONNX-like MegaDetector v1000 returning raw output, one set of boxes per image in the batch"""
    model_type = "megadetector_v1000"

    def __init__(self, per_image):
        self.per_image = per_image

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _names, feed):
        n = feed["images"].shape[0]
        return [np.stack([_raw(self.per_image[i % len(self.per_image)]) for i in range(n)])]


def _images(tmp_path, n):
    paths = []
    for i in range(n):
        path = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (640, 480), (90, 90, 90)).save(path)
        paths.append(str(path))
    return paths


def _convert(boxes, conf=0.1):
    """Run one image of raw v1000 output through _convert_detections on a 960x960 input"""
    batch = (np.zeros((1, 3, 960, 960), np.float32), ["img.jpg"], [0], np.array([[960, 960]]))
    return detection._convert_detections(_raw(boxes)[None], batch, letterbox=False,
                                         confidence_threshold=conf, model_type="megadetector_v1000")[0]


class TestConvertV1000:
    def test_overlapping_box_of_same_class_is_dropped(self):
        result = _convert([(100, 100, 50, 50, 0, 0.9), (102, 100, 50, 50, 0, 0.8)])
        assert [d["conf"] for d in result["detections"]] == pytest.approx([0.9])

    def test_overlapping_boxes_of_different_classes_are_kept(self):
        result = _convert([(100, 100, 50, 50, 0, 0.9), (102, 100, 50, 50, 1, 0.8)])
        assert [d["category"] for d in result["detections"]] == [1, 2]

    def test_moderate_overlap_is_kept_at_iou_0_7(self):
        """Same-class boxes with IoU about 0.6 are both kept: sorrel uses IoU 0.7, not v5's 0.45"""
        result = _convert([(100, 100, 100, 100, 0, 0.9), (125, 100, 100, 100, 0, 0.8)])
        assert len(result["detections"]) == 2

    def test_box_is_converted_to_corner_and_size(self):
        det = _convert([(480, 480, 96, 192, 2, 0.5)])["detections"][0]
        assert [det["bbox_x"], det["bbox_y"], det["bbox_w"], det["bbox_h"]] == pytest.approx([0.45, 0.4, 0.1, 0.2])
        assert det["conf"] == pytest.approx(0.5)
        assert det["category"] == 3

    def test_threshold_below_old_fixed_floor_is_used(self):
        """The old export dropped everything under 0.25 regardless of confidence_threshold"""
        assert len(_convert([(100, 100, 50, 50, 0, 0.15)])["detections"]) == 1
        assert len(_convert([(100, 100, 50, 50, 0, 0.15)], conf=0.2)["detections"]) == 0

    def test_empty_image(self):
        result = _convert([])
        assert result["detections"] == []
        assert result["category"] == 0


class TestDetectV1000:
    def test_every_image_in_a_batch_gets_its_own_detections(self, tmp_path):
        """The old export only filled the first image of a batch and returned zeros for the rest"""
        detector = FakeV1000([[(480, 480, 100, 100, 0, 0.9)],
                              [],
                              [(300, 400, 80, 120, 1, 0.7), (700, 500, 60, 60, 2, 0.6)]])
        results, failed = detection.detect(detector, _images(tmp_path, 3), 960, 960,
                                           batch_size=3, num_workers=0, quiet=True)
        assert failed == []
        assert [len(r["detections"]) for r in results] == [1, 0, 2]
        # MegaDetector classes 0, 1, 2 are reported as categories 1, 2, 3
        assert [d["category"] for d in results[2]["detections"]] == [2, 3]
        assert results[1]["category"] == 0

    def test_old_export_with_nms_built_in_is_rejected(self, tmp_path):
        class OldExport(FakeV1000):
            def run(self, _names, feed):
                return [np.zeros((feed["images"].shape[0], 300, 6), np.float32)]

        with pytest.raises(ValueError, match="nms=False"):
            detection.detect(OldExport([]), _images(tmp_path, 2), 960, 960,
                             batch_size=2, num_workers=0, quiet=True)


def _real_onnxruntime() -> bool:
    import onnxruntime as ort
    # conftest installs a stub module when onnxruntime is missing
    return hasattr(ort, "__version__")


@pytest.mark.skipif(not SORREL.is_file() or not _real_onnxruntime(),
                    reason="needs tests/fixtures/md_v1000.0.0-sorrel.onnx and onnxruntime")
def test_real_model_batch_matches_one_at_a_time():
    images = sorted((Path(__file__).parent.parent / "examples" / "BUOW").glob("*.JPG"))[:4]
    if len(images) < 2:
        pytest.skip("needs the example images in examples/BUOW")
    detector = detection.load_detector(SORREL, device="cpu")
    files = [str(p) for p in images]
    batched, _ = detection.detect(detector, files, 1280, 1280, batch_size=len(files), num_workers=0)
    single, _ = detection.detect(detector, files, 1280, 1280, batch_size=1, num_workers=0)
    for b, s in zip(batched, single):
        assert [d["category"] for d in b["detections"]] == [d["category"] for d in s["detections"]]
        assert [d["conf"] for d in b["detections"]] == pytest.approx([d["conf"] for d in s["detections"]], abs=1e-3)
    assert any(r["detections"] for r in batched[1:])
