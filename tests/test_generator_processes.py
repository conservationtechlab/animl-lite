from __future__ import annotations

import gc
import inspect
import multiprocessing
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from animl import classification, detection, reid
from animl.generator import ManifestGenerator


def _make_manifest(tmp_path, n=7):
    """Images of varying size and mode, a missing file, a corrupt file, a bbox past the image edge"""
    rows = []
    for i in range(n):
        path = tmp_path / f"img{i}.png"
        mode = "L" if i == 2 else "RGB"
        Image.effect_noise((30 + 5 * i, 20 + 3 * i), 60).convert(mode).save(path)
        rows.append({"filepath": str(path), "frame": 0, "bbox_x": 0.1, "bbox_y": 0.2, "bbox_w": 0.5, "bbox_h": 0.4})
    if n > 5:
        rows[3]["filepath"] = str(tmp_path / "missing.png")
        (tmp_path / "corrupt.png").write_bytes(b"not an image")
        rows[4]["filepath"] = str(tmp_path / "corrupt.png")
        rows[5].update(bbox_x=0.8, bbox_w=0.9, bbox_h=0.9)  # runs past the edge
    return pd.DataFrame(rows)


def _assert_same(serial, parallel):
    assert len(serial) == len(parallel)
    for (sb, sf), (pb, pf) in zip(serial, parallel):
        assert sf == pf
        if sb is None:
            assert pb is None
            continue
        assert len(sb) == len(pb)
        np.testing.assert_array_equal(sb[0], pb[0])
        assert sb[0].dtype == pb[0].dtype
        assert sb[1] == pb[1]
        np.testing.assert_array_equal(sb[2], pb[2])
        assert sb[2].dtype == pb[2].dtype
        np.testing.assert_array_equal(sb[3], pb[3])
        np.testing.assert_array_equal(sb[4], pb[4])
        assert sb[4].dtype == pb[4].dtype


CASES = [
    dict(crop=False),
    dict(crop=True, crop_coord="relative"),
    dict(crop=True, crop_coord="relative", letterbox=True),
    dict(crop=False, letterbox=True, normalize=False),
    dict(crop=False, normalize={"mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}),
    dict(crop=False, normalize={}),
]


class TestEquivalence:
    @pytest.mark.parametrize("kwargs", CASES)
    @pytest.mark.parametrize("processes,batch_size", [(2, 2), (3, 3)])
    def test_batches_are_identical_to_serial(self, tmp_path, kwargs, processes, batch_size):
        manifest = _make_manifest(tmp_path, 7)  # 4 batches at size 2, 3 at size 3 (odd, the last has one item)
        common = dict(resize_height=16, resize_width=12, batch_size=batch_size, num_workers=0, **kwargs)
        serial = list(ManifestGenerator(manifest, **common))
        parallel = list(ManifestGenerator(manifest, decode_processes=processes, **common))
        assert any(f for _, f in serial)  # the failed rows are part of what is compared
        _assert_same(serial, parallel)

    def test_absolute_crop_coordinates(self, tmp_path):
        manifest = _make_manifest(tmp_path, 6)
        manifest[["bbox_x", "bbox_y", "bbox_w", "bbox_h"]] = [5, 4, 20, 10]
        common = dict(resize_height=16, resize_width=16, batch_size=2, crop=True, crop_coord="absolute")
        _assert_same(list(ManifestGenerator(manifest, **common)),
                     list(ManifestGenerator(manifest, decode_processes=2, **common)))

    def test_an_all_failed_batch_and_a_shuffled_index(self, tmp_path):
        manifest = _make_manifest(tmp_path, 6).iloc[[4, 3, 0, 1, 5, 2]]  # first batch of two fails entirely
        manifest.index = [10, 11, 12, 13, 14, 15]
        common = dict(resize_height=8, resize_width=8, batch_size=2, crop=False)
        serial = list(ManifestGenerator(manifest, **common))
        assert serial[0][0] is None
        _assert_same(serial, list(ManifestGenerator(manifest, decode_processes=2, **common)))

    def test_video_frames(self, tmp_path):
        cv2 = pytest.importorskip("cv2")
        if not hasattr(cv2, "VideoWriter"):
            pytest.skip("OpenCV is stubbed")
        path = tmp_path / "clip.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (32, 24))
        if not writer.isOpened():
            pytest.skip("no mp4 writer in this OpenCV build")
        for i in range(6):
            writer.write(np.full((24, 32, 3), 40 * i, dtype=np.uint8))
        writer.release()
        manifest = pd.DataFrame({"filepath": [str(path)] * 4, "frame": [0, 2, 4, 99]})
        common = dict(resize_height=8, resize_width=8, batch_size=2, crop=False)
        serial = list(ManifestGenerator(manifest, **common))
        _assert_same(serial, list(ManifestGenerator(manifest, decode_processes=2, **common)))
        assert serial[1][1] == [3]  # the frame that does not exist is a failed row

    def test_empty_manifest(self, tmp_path):
        manifest = _make_manifest(tmp_path, 1).iloc[0:0]
        assert list(ManifestGenerator(manifest, resize_height=8, resize_width=8, decode_processes=2)) == []

    def test_can_be_iterated_twice(self, tmp_path):
        manifest = _make_manifest(tmp_path, 6)
        gen = ManifestGenerator(manifest, resize_height=8, resize_width=8, batch_size=2, crop=False,
                                decode_processes=2)
        _assert_same(list(gen), list(gen))


class TestOrderAndBounds:
    def test_slow_early_batch_does_not_reorder(self, tmp_path):
        """Batches come out in manifest order, whichever worker finishes first"""
        big = tmp_path / "big.png"
        Image.effect_noise((3000, 3000), 60).convert("RGB").save(big)
        small = _make_manifest(tmp_path, 3)
        manifest = pd.concat([pd.DataFrame({"filepath": [str(big)]}), small[["filepath"]]], ignore_index=True)
        gen = ManifestGenerator(manifest, resize_height=8, resize_width=8, batch_size=1, crop=False,
                                decode_processes=3)
        files = [f for batch, _ in gen if batch is not None for f in batch[1]]
        assert files == manifest["filepath"].tolist()

    def test_only_a_window_of_batches_is_submitted_ahead(self, tmp_path, monkeypatch):
        import animl.generator as module
        submitted = []

        class Spy(module.ProcessPoolExecutor):
            def submit(self, fn, *args, **kwargs):
                submitted.append(args[1])
                return super().submit(fn, *args, **kwargs)

        monkeypatch.setattr(module, "ProcessPoolExecutor", Spy)
        manifest = _make_manifest(tmp_path, 7)
        gen = ManifestGenerator(manifest, resize_height=8, resize_width=8, batch_size=1, crop=False,
                                prefetch_size=2, decode_processes=2)
        it = iter(gen)
        next(it)
        assert submitted == [0, 1, 2]  # a window of 2, and one more as the first batch came out
        it.close()


class TestShutdown:
    def test_leaving_the_loop_early_leaves_no_child_process(self, tmp_path):
        manifest = _make_manifest(tmp_path, 12)
        gen = ManifestGenerator(manifest, resize_height=8, resize_width=8, batch_size=1, crop=False,
                                decode_processes=2)
        it = iter(gen)
        next(it)
        start = time.time()
        it.close()
        assert multiprocessing.active_children() == []
        assert time.time() - start < 30

    def test_a_dropped_iterator_stops_the_pool_when_collected(self, tmp_path):
        manifest = _make_manifest(tmp_path, 12)
        gen = ManifestGenerator(manifest, resize_height=8, resize_width=8, batch_size=1, crop=False,
                                decode_processes=2)
        for _batch in gen:
            break
        gc.collect()
        assert multiprocessing.active_children() == []

    def test_an_exception_in_the_loop_stops_the_pool(self, tmp_path):
        manifest = _make_manifest(tmp_path, 6)
        gen = ManifestGenerator(manifest, resize_height=8, resize_width=8, batch_size=1, crop=False,
                                decode_processes=2)
        with pytest.raises(RuntimeError):
            for _batch in gen:
                raise RuntimeError("consumer failed")
        gc.collect()
        assert multiprocessing.active_children() == []


class TestDefault:
    def test_default_is_serial(self, tmp_path):
        assert inspect.signature(ManifestGenerator).parameters["decode_processes"].default == 0
        for fn in (detection.detect, classification.classify, reid.extract_reid_embeddings):
            assert inspect.signature(fn).parameters["decode_processes"].default == 0
        manifest = _make_manifest(tmp_path, 2)
        gen = ManifestGenerator(manifest, resize_height=8, resize_width=8)
        assert gen.decode_processes == 0
        threaded = iter(gen)  # num_workers defaults to 2: the prefetch thread, as before
        assert threaded.gi_code.co_name == "_iter_with_prefetch"
        threaded.close()
        serial = iter(ManifestGenerator(manifest, resize_height=8, resize_width=8, num_workers=0))
        assert serial.gi_code.co_name == "_iter_single_threaded"
        serial.close()
        assert multiprocessing.active_children() == []

    def test_existing_positional_arguments_keep_their_place(self):
        params = list(inspect.signature(classification.classify).parameters)
        assert params.index("out_file") == params.index("num_workers") + 1
        assert params[-1] == "decode_processes"


class FakeDetector:
    model_type = "megadetector_v1000"

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _names, feed):
        x = feed["images"]
        m = x.reshape(x.shape[0], -1).mean(axis=1)
        boxes = np.zeros((x.shape[0], 1, 6), dtype=np.float32)
        boxes[:, 0, 0:4] = [100, 100, 400, 400]
        boxes[:, 0, 4] = 0.5 + m / 4  # confidence follows the pixels, so each image has its own result
        return [boxes]


class FakeClassifier:
    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _names, feed):
        x = feed["input"]
        m = x.reshape(x.shape[0], -1).mean(axis=1)
        return [np.stack([m * 4, m * 2, np.zeros_like(m)], axis=1).astype(np.float32)]


class TestPublicFunctions:
    def test_detect_gives_the_same_results(self, tmp_path):
        files = _make_manifest(tmp_path, 7)["filepath"].tolist()
        kwargs = dict(resize_width=32, resize_height=32, batch_size=2, num_workers=0)
        serial, serial_failed = detection.detect(FakeDetector(), files, **kwargs)
        parallel, parallel_failed = detection.detect(FakeDetector(), files, decode_processes=2, **kwargs)
        assert len(serial_failed) == 2
        assert serial_failed == parallel_failed
        assert serial == parallel

    def test_classify_gives_the_same_results(self, tmp_path):
        manifest = _make_manifest(tmp_path, 7)
        kwargs = dict(resize_width=16, resize_height=16, batch_size=3, num_workers=0)
        serial, serial_failed = classification.classify(FakeClassifier(), manifest.copy(), **kwargs)
        parallel, parallel_failed = classification.classify(FakeClassifier(), manifest.copy(),
                                                            decode_processes=2, **kwargs)
        assert len(serial_failed) == 2
        assert serial_failed == parallel_failed
        np.testing.assert_array_equal(serial, parallel)

    def test_reid_embeddings_are_the_same(self, tmp_path):
        manifest = _make_manifest(tmp_path, 7)
        kwargs = dict(resize=16, batch_size=2, num_workers=0, normalize={"mean": [0.5] * 3, "std": [0.5] * 3})
        serial = reid.extract_reid_embeddings(FakeClassifier(), manifest.copy(), **kwargs)
        parallel = reid.extract_reid_embeddings(FakeClassifier(), manifest.copy(), decode_processes=2, **kwargs)
        np.testing.assert_array_equal(serial, parallel)


class TestStreaming:
    def test_iter_manifest_batches_passes_decode_processes_on(self, tmp_path):
        from animl import streaming
        manifest = _make_manifest(tmp_path, 7)
        kwargs = dict(resize_width=16, resize_height=16, batch_size=2, num_workers=0)
        assert streaming.iter_manifest_batches(manifest, **kwargs).decode_processes == 0
        parallel = streaming.iter_manifest_batches(manifest, decode_processes=2, **kwargs)
        assert parallel.decode_processes == 2
        _assert_same(list(streaming.iter_manifest_batches(manifest, **kwargs)), list(parallel))
