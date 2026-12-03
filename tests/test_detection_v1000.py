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
from animl.utils.general import non_max_suppression_v1000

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


class TestNonMaxSuppressionV1000:
    def test_overlapping_box_of_same_class_is_dropped(self):
        raw = _raw([(100, 100, 50, 50, 0, 0.9), (102, 100, 50, 50, 0, 0.8)])[None]
        out = non_max_suppression_v1000(raw, conf_thres=0.1)
        assert len(out[0]) == 1
        assert out[0][0, 4] == pytest.approx(0.9)

    def test_overlapping_boxes_of_different_classes_are_kept(self):
        raw = _raw([(100, 100, 50, 50, 0, 0.9), (102, 100, 50, 50, 1, 0.8)])[None]
        out = non_max_suppression_v1000(raw, conf_thres=0.1)
        assert sorted(out[0][:, 5]) == [0, 1]

    def test_box_is_converted_to_corners(self):
        out = non_max_suppression_v1000(_raw([(100, 200, 40, 60, 2, 0.5)])[None], conf_thres=0.1)
        assert out[0][0].tolist() == pytest.approx([80, 170, 120, 230, 0.5, 2])

    def test_threshold_below_old_fixed_floor_is_used(self):
        """The old export dropped everything under 0.25 regardless of confidence_threshold"""
        out = non_max_suppression_v1000(_raw([(100, 100, 50, 50, 0, 0.15)])[None], conf_thres=0.1)
        assert len(out[0]) == 1

    def test_empty_image(self):
        out = non_max_suppression_v1000(_raw([])[None], conf_thres=0.1)
        assert out[0].shape == (0, 6)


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
