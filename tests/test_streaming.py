from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from animl import classification, detection, streaming


class FakeDetector:
    """ONNX-like detector with one fixed box; counts the batches it ran."""
    def __init__(self):
        # raw v1000 output [4 + n_classes, anchors]: one box at x, y 300-700 (center 500, size 400)
        # scored 0.8 for class 0; the other anchors are empty
        self.boxes = np.zeros((4 + 3, 8), dtype=np.float32)
        self.boxes[:, 0] = [500, 500, 400, 400, 0.8, 0, 0]
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _names, feed):
        self.calls += 1
        return [np.repeat(self.boxes[np.newaxis], feed["images"].shape[0], axis=0)]


class FakeClassifier:
    """Logits of 3 classes that depend on the mean pixel value, so each item has its own row"""
    def __init__(self):
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _names, feed):
        self.calls += 1
        x = feed["input"]
        m = x.reshape(x.shape[0], -1).mean(axis=1)
        return [np.stack([m * 4, m * 2, np.zeros_like(m)], axis=1).astype(np.float32)]


def _paths(tmp_path, n, missing_at=()):
    paths = []
    for i in range(n):
        path = tmp_path / f"img{i}.jpg"
        if i not in missing_at:
            Image.new("RGB", (64, 48), (20 * i % 250, 90, 90)).save(path)
        paths.append(str(path))
    return paths


def _manifest_batches(paths, batch_size=2, num_workers=0, **kwargs):
    return streaming.iter_manifest_batches(pd.DataFrame({"filepath": paths}), 96, 96,
                                           batch_size=batch_size, num_workers=num_workers, **kwargs)


class TestDetectBatches:
    def test_one_result_per_batch_with_progress(self, tmp_path):
        paths = _paths(tmp_path, 5)
        seen = []
        steps = list(streaming.detect_batches(FakeDetector(), _manifest_batches(paths),
                                              model_type="megadetector_v1000", total_items=5,
                                              on_progress=seen.append))
        assert [len(s.results) for s in steps] == [2, 2, 1]
        assert [r["filepath"] for s in steps for r in s.results] == paths
        assert [s.progress for s in steps] == seen
        last = steps[-1].progress
        assert (last.batches_done, last.batches_total, last.items_done, last.items_total) == (3, 3, 5, 5)

    def test_failed_items_are_reported_in_their_batch(self, tmp_path):
        paths = _paths(tmp_path, 4, missing_at=(1,))
        steps = list(streaming.detect_batches(FakeDetector(), _manifest_batches(paths),
                                              model_type="megadetector_v1000"))
        assert [len(s.results) for s in steps] == [1, 2]
        assert steps[0].failed == [1]
        assert steps[-1].progress.items_failed == 1
        assert steps[-1].progress.items_done == 4

    def test_a_batch_in_which_everything_failed_gives_no_results_but_progress(self, tmp_path):
        paths = _paths(tmp_path, 3, missing_at=(0, 1))
        steps = list(streaming.detect_batches(FakeDetector(), _manifest_batches(paths),
                                              model_type="megadetector_v1000"))
        assert steps[0].results == [] and steps[0].failed == [0, 1]
        assert steps[0].progress.batches_done == 1

    def test_accepts_the_callers_own_iterator(self, tmp_path):
        """No manifest, no length: batches built by the caller; failed items are opaque to the library"""
        paths = _paths(tmp_path, 4)
        source = _manifest_batches(paths)

        def own():
            for batch, _failed in source:
                yield batch, ["opaque-id"] if batch[1][0].endswith("img0.jpg") else []

        steps = list(streaming.detect_batches(FakeDetector(), own(), model_type="megadetector_v1000"))
        assert steps[0].failed == ["opaque-id"]
        assert steps[0].progress.batches_total is None
        assert steps[1].progress.items_done == 5  # two loaded + one opaque failure, then two loaded

    def test_model_type_can_be_given_without_setting_an_attribute_on_the_session(self, tmp_path):
        paths = _paths(tmp_path, 1)
        (step,) = streaming.detect_batches(FakeDetector(), _manifest_batches(paths), model_type="MegaDetector_v1000")
        assert step.results[0]["detections"][0]["category"] == 1  # megadetector categories start at 1

    def test_cancel_stops_between_batches_and_runs_no_more_inference(self, tmp_path):
        paths = _paths(tmp_path, 6)
        detector = FakeDetector()
        cancel = threading.Event()
        got = []
        with pytest.raises(streaming.Cancelled) as info:
            for step in streaming.detect_batches(detector, _manifest_batches(paths), should_cancel=cancel.is_set,
                                                 model_type="megadetector_v1000"):
                got.append(step)
                cancel.set()  # the caller decides after the first batch
        assert len(got) == 1
        assert detector.calls == 1
        assert info.value.batches_done == 1

    def test_leaving_the_loop_early_stops_the_prefetch_thread(self, tmp_path):
        paths = _paths(tmp_path, 12)
        loader = _manifest_batches(paths, batch_size=1, num_workers=1, prefetch_size=1)
        before = threading.active_count()
        stream = streaming.detect_batches(FakeDetector(), loader, model_type="megadetector_v1000")
        next(stream)
        assert threading.active_count() == before + 1
        stream.close()
        assert threading.active_count() == before


class TestClassifyBatches:
    def test_predictions_are_softmaxed_per_item_and_rows_are_reported(self, tmp_path):
        paths = _paths(tmp_path, 5, missing_at=(2,))
        steps = list(streaming.classify_batches(FakeClassifier(), _manifest_batches(paths, crop=False)))
        rows = [r for s in steps for r in s.rows]
        assert rows == [0, 1, 3, 4]
        scores = np.vstack([s.predictions for s in steps])
        assert scores.shape == (4, 3)
        assert np.allclose(scores.sum(axis=1), 1.0)  # normalised over classes, not over the batch
        assert steps[-1].progress.items_failed == 1

    def test_batch_size_does_not_change_the_scores(self, tmp_path):
        paths = _paths(tmp_path, 5)
        one = np.vstack([s.predictions for s in streaming.classify_batches(
            FakeClassifier(), _manifest_batches(paths, batch_size=1))])
        many = np.vstack([s.predictions for s in streaming.classify_batches(
            FakeClassifier(), _manifest_batches(paths, batch_size=5))])
        assert np.allclose(one, many, atol=1e-6)

    def test_cancel(self, tmp_path):
        paths = _paths(tmp_path, 4)
        calls = iter([False, True])
        with pytest.raises(streaming.Cancelled):
            list(streaming.classify_batches(FakeClassifier(), _manifest_batches(paths),
                                            should_cancel=lambda: next(calls)))


class TestDetectAndClassifyHooks:
    def test_detect_reports_progress_and_matches_a_plain_run(self, tmp_path):
        paths = _paths(tmp_path, 5)
        seen = []
        plain = detection.detect(FakeDetector(), paths, 96, 96, num_workers=0, batch_size=2)
        hooked = detection.detect(FakeDetector(), paths, 96, 96, num_workers=0, batch_size=2, progress=seen.append)
        assert hooked == plain
        assert [p.batches_done for p in seen] == [1, 2, 3]

    def test_detect_cancel_carries_the_partial_result_and_writes_the_checkpoint(self, tmp_path, monkeypatch):
        monkeypatch.setattr('builtins.input', lambda *_: 'y')  # check_file asks before loading a checkpoint
        paths = _paths(tmp_path, 6)
        checkpoint = str(tmp_path / "ckpt.json")
        calls = iter([False, False, True])
        with pytest.raises(streaming.Cancelled) as info:
            detection.detect(FakeDetector(), paths, 96, 96, num_workers=0, batch_size=2,
                             checkpoint_path=checkpoint, should_cancel=lambda: next(calls))
        results, failed = info.value.partial
        assert [r["filepath"] for r in results] == paths[:4]
        assert failed == []
        # a second run resumes from the checkpoint and does only the rest
        detector = FakeDetector()
        results, _ = detection.detect(detector, paths, 96, 96, num_workers=0, batch_size=2,
                                      checkpoint_path=checkpoint)
        assert [r["filepath"] for r in results] == paths
        assert detector.calls == 1

    def test_classify_reports_progress_and_cancel_carries_partial(self, tmp_path):
        paths = _paths(tmp_path, 4)
        seen = []
        full, _ = classification.classify(FakeClassifier(), paths, 96, 96, num_workers=0, batch_size=2,
                                          crop=False, progress=seen.append)
        assert [p.items_done for p in seen] == [2, 4]
        calls = iter([False, True])
        with pytest.raises(streaming.Cancelled) as info:
            classification.classify(FakeClassifier(), paths, 96, 96, num_workers=0, batch_size=2, crop=False,
                                    should_cancel=lambda: next(calls))
        partial, failed = info.value.partial
        assert np.allclose(partial, full[:2]) and failed == []

    def test_default_arguments_are_unchanged(self):
        import inspect
        assert inspect.signature(detection.detect).parameters["progress"].default is None
        assert inspect.signature(classification.classify).parameters["should_cancel"].default is None
