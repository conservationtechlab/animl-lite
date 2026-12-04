"""
Batch streaming for callers that drive animl-lite themselves (job systems, services, GUIs)

detect(), classify() and reid.extract_reid_embeddings() run a whole list of files in one call. This module exposes the same steps
one batch at a time, so a caller can

* feed batches from its own iterator (``detect_batches``, ``classify_batches`` and ``embed_batches``
  take any iterable
  of ``(batch, failed)`` pairs; ``iter_manifest_batches`` builds one from a manifest),
* receive the results of each batch as soon as it is computed,
* be told how far it is (a ``Progress`` per batch, or a callback),
* cancel between batches (a ``should_cancel`` callable, e.g. ``threading.Event.is_set``), and
* stop prefetching at once: closing the iterator, or leaving the ``for`` loop, stops the loader
  thread of the manifest generator.

There is no global state. The only thread is the manifest generator's prefetch thread, which is
owned by the iterator and stopped when it is closed or garbage collected; pass ``num_workers=0``
for none at all. With ``decode_processes > 0`` images are decoded in that many worker processes instead
(see ManifestGenerator; the script needs an ``if __name__ == "__main__":`` guard), also stopped when the
iterator is closed or garbage collected.

A batch is the tuple ``ManifestGenerator`` produces: ``(images, file_paths, frames, sizes, rows)``
with ``images`` a float32 array of shape (B, C, H, W) and ``sizes`` the original (height, width) of
each image, or ``None`` when every item of the batch failed to load. ``failed`` is passed through
untouched: ``ManifestGenerator`` gives the manifest rows that failed to load, a caller's own
iterator may give anything (file names, ids).

Cancelling raises ``Cancelled`` between batches, never inside one, and never returns a short result
silently: ``Cancelled.partial`` holds what was finished.
"""
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, Union
import numpy as np
import pandas as pd

from animl import generator
from animl.utils.general import ScoreWeights, softmax
from animl.utils.visualization import MD_LABELS


class Cancelled(Exception):
    """
    Raised between batches when should_cancel() returned True.

    Attributes:
        partial: what was finished before the cancel. For detect(): (results, failed_files);
                 for classify(): (predictions, failed_rows); for extract_reid_embeddings():
                 (embeddings, failed_rows); for the *_batches iterators: None,
                 because the caller already received every earlier batch.
        batches_done (int): number of batches that were finished
    """
    def __init__(self, partial: Any = None, batches_done: int = 0) -> None:
        super().__init__(f"cancelled after {batches_done} batches")
        self.partial = partial
        self.batches_done = batches_done


@dataclass(frozen=True)
class Progress:
    """
    How far a run is, reported after every batch.

    Attributes:
        batches_done (int): batches finished, including batches in which every item failed to load
        items_done (int): items finished (loaded or failed)
        items_failed (int): items that failed to load
        batches_total (Optional[int]): None when the source has no length
        items_total (Optional[int]): None when not given
    """
    batches_done: int
    items_done: int
    items_failed: int
    batches_total: Optional[int] = None
    items_total: Optional[int] = None


@dataclass(frozen=True)
class DetectionBatchResult:
    """
    Result of one detector batch.

    Attributes:
        index (int): position of the batch, from 0
        results (list[dict]): one dict per image that loaded, as detect() returns them
        failed (list): the failed items of this batch, as given by the batch source
        progress (Progress): state after this batch
    """
    index: int
    results: list
    failed: list
    progress: Progress


@dataclass(frozen=True)
class ClassificationBatchResult:
    """
    Result of one classifier batch.

    Attributes:
        index (int): position of the batch, from 0
        predictions (Optional[np.ndarray]): softmaxed scores, one row per item that loaded, in
                                            batch order; None if the whole batch failed
        rows (list): for each prediction row, the manifest row it belongs to (the last element of
                     the batch tuple), or an empty list if the source gave none
        failed (list): the failed items of this batch, as given by the batch source
        progress (Progress): state after this batch
    """
    index: int
    predictions: Optional[np.ndarray]
    rows: list
    failed: list
    progress: Progress


def iter_manifest_batches(manifest: pd.DataFrame,
                          resize_width: int,
                          resize_height: int,
                          file_col: str = 'filepath',
                          crop: bool = False,
                          crop_coord: str = 'relative',
                          normalize: Union[bool, dict] = True,
                          letterbox: bool = True,
                          batch_size: int = 1,
                          prefetch_size: int = 2,
                          num_workers: int = 2,
                          decode_processes: int = 0,
                          quiet: bool = True) -> generator.ManifestGenerator:
    """
    Make the loader that detect(), classify() and extract_reid_embeddings() use, for use with
    detect_batches, classify_batches and embed_batches.

    ``normalize`` is True, False or a dict with "mean" and "std", as ManifestGenerator takes it
    (re-identification models use a dict, e.g. reid.MIEWID_NORMALIZE).

    Returns:
        a ManifestGenerator. ``len()`` is the number of batches, ``.manifest`` the manifest it
        reads (failed rows index into it). Iterating gives (batch, failed_rows) pairs.
    """
    return generator.ManifestGenerator(manifest,
                                       resize_width=resize_width,
                                       resize_height=resize_height,
                                       file_col=file_col,
                                       crop=crop,
                                       crop_coord=crop_coord,
                                       normalize=normalize,
                                       letterbox=letterbox,
                                       batch_size=batch_size,
                                       prefetch_size=prefetch_size,
                                       num_workers=num_workers,
                                       decode_processes=decode_processes,
                                       quiet=quiet)


def detect_batch(detector,
                 batch,
                 letterbox: bool = True,
                 category_map: Optional[dict] = MD_LABELS,
                 confidence_threshold: float = 0.1,
                 model_type: Optional[str] = None,
                 calculate_clarity: bool = False,
                 aspect_mode: Optional[str] = None,
                 score_weights: Optional[ScoreWeights] = None) -> list:
    """
    Run the detector on one batch and convert the output, exactly as detect() does.

    Args:
        detector: an ONNX Runtime session, or anything with get_inputs() and run()
        batch (tuple): a batch as described in the module docstring (not None)
        letterbox (bool): True if the images were letterboxed when loaded
        category_map (dict): category id to label
        confidence_threshold (float): detections below this are dropped
        model_type (str): overrides detector.model_type, which load_detector() sets. Needed for
                          a session that was not made by load_detector()
        calculate_clarity, aspect_mode, score_weights: see detect()

    Returns:
        list of dicts, one per image in the batch
    """
    # imported here: detection imports this module's sibling generator, not this module
    from animl.detection import _convert_detections
    if model_type is None:
        model_type = getattr(detector, 'model_type', 'megadetector_v1000')
    category_map = {int(k) if isinstance(k, str) and k.isdigit() else k: v
                    for k, v in (category_map or MD_LABELS).items()}
    input_name = detector.get_inputs()[0].name
    outputs = detector.run(None, {input_name: batch[0]})[0]
    return _convert_detections(outputs,
                               batch,
                               letterbox,
                               confidence_threshold=confidence_threshold,
                               category_map=category_map,
                               model_type=str(model_type).lower(),
                               calculate_clarity=calculate_clarity,
                               aspect_mode=aspect_mode,
                               score_weights=score_weights)


@dataclass(frozen=True)
class EmbeddingBatchResult:
    """
    Result of one embedding (re-identification) batch.

    Attributes:
        index (int): position of the batch, from 0
        embeddings (Optional[np.ndarray]): one embedding per item that loaded, in batch order;
                                           None if the whole batch failed
        rows (list): for each embedding, the manifest row it belongs to (the last element of the
                     batch tuple), or an empty list if the source gave none
        failed (list): the failed items of this batch, as given by the batch source
        progress (Progress): state after this batch
    """
    index: int
    embeddings: Optional[np.ndarray]
    rows: list
    failed: list
    progress: Progress


def classify_batch(model, batch) -> np.ndarray:
    """
    Run the classifier on one batch and softmax each row, exactly as classify() does.

    Args:
        model: an ONNX Runtime session, or anything with get_inputs() and run()
        batch (tuple): a batch as described in the module docstring (not None)

    Returns:
        np.ndarray of shape (items, classes), each row summing to 1
    """
    output = model.run(None, {model.get_inputs()[0].name: batch[0]})[0]
    return softmax(output)


def embed_batch(model, batch) -> np.ndarray:
    """
    Run an embedding model (e.g. MiewID, MegaDescriptor) on one batch, as extract_reid_embeddings() does.

    Args:
        model: an ONNX Runtime session, or anything with get_inputs() and run()
        batch (tuple): a batch as described in the module docstring (not None)

    Returns:
        np.ndarray of shape (items, dimensions): the model's first output, unchanged
    """
    return model.run(None, {model.get_inputs()[0].name: batch[0]})[0]


def _batch_rows(batch) -> list:
    """The manifest rows of a batch's items, or [] if the source gave none."""
    return [] if batch is None or len(batch) < 5 else [int(r) for r in batch[4]]


def _drive(batches: Iterable, should_cancel: Optional[Callable[[], bool]], total_items: Optional[int],
           on_progress: Optional[Callable[[Progress], None]], step: Callable, make: Callable) -> Iterator:
    """Shared loop: cancel check before each batch, progress after, loader closed on exit."""
    try:
        total_batches = len(batches)  # type: ignore[arg-type]
    except TypeError:
        total_batches = None
    iterator = iter(batches)
    done_items = failed_items = 0
    try:
        for index, (batch, failed) in _pull(iterator, should_cancel):
            n_loaded = 0 if batch is None else len(batch[0])
            done_items += n_loaded + len(failed)
            failed_items += len(failed)
            outcome = step(batch)
            progress = Progress(batches_done=index + 1, items_done=done_items, items_failed=failed_items,
                                batches_total=total_batches, items_total=total_items)
            result = make(index, outcome, batch, failed, progress)
            if on_progress is not None:
                on_progress(progress)
            yield result
    finally:
        close = getattr(iterator, 'close', None)
        if close is not None:
            close()


def _pull(iterator: Iterator, should_cancel: Optional[Callable[[], bool]]):
    """Yield (index, item), asking should_cancel before each item is fetched."""
    index = 0
    while True:
        if should_cancel is not None and should_cancel():
            raise Cancelled(None, index)
        try:
            item = next(iterator)
        except StopIteration:
            return
        yield index, item
        index += 1


def detect_batches(detector,
                   batches: Iterable,
                   letterbox: bool = True,
                   category_map: Optional[dict] = MD_LABELS,
                   confidence_threshold: float = 0.1,
                   model_type: Optional[str] = None,
                   calculate_clarity: bool = False,
                   aspect_mode: Optional[str] = None,
                   score_weights: Optional[ScoreWeights] = None,
                   total_items: Optional[int] = None,
                   should_cancel: Optional[Callable[[], bool]] = None,
                   on_progress: Optional[Callable[[Progress], None]] = None) -> Iterator[DetectionBatchResult]:
    """
    Detect on a stream of batches, yielding one DetectionBatchResult per batch.

    Args:
        detector: an ONNX Runtime session or anything with get_inputs() and run()
        batches (Iterable): (batch, failed) pairs; a ManifestGenerator, or the caller's own iterator
        total_items (int): number of items expected, for Progress.items_total
        should_cancel (callable): called before each batch is fetched; if it returns True,
                                  Cancelled is raised. Nothing is lost: every earlier batch was yielded
        on_progress (callable): called with a Progress after each batch, before it is yielded
        other args: see detect_batch()

    The iterator closes ``batches`` when it ends, fails or is closed, which stops a ManifestGenerator's
    prefetch thread.
    """
    def step(batch):
        if batch is None:
            return []
        return detect_batch(detector, batch, letterbox=letterbox, category_map=category_map,
                            confidence_threshold=confidence_threshold, model_type=model_type,
                            calculate_clarity=calculate_clarity, aspect_mode=aspect_mode,
                            score_weights=score_weights)

    def make(index, results, batch, failed, progress):
        return DetectionBatchResult(index, results, list(failed), progress)

    return _drive(batches, should_cancel, total_items, on_progress, step, make)


def classify_batches(model,
                     batches: Iterable,
                     total_items: Optional[int] = None,
                     should_cancel: Optional[Callable[[], bool]] = None,
                     on_progress: Optional[Callable[[Progress], None]] = None) -> Iterator[ClassificationBatchResult]:
    """
    Classify a stream of batches, yielding one ClassificationBatchResult per batch.

    Arguments and behaviour as detect_batches().
    """
    def step(batch):
        return None if batch is None else classify_batch(model, batch)

    def make(index, predictions, batch, failed, progress):
        rows: Sequence = _batch_rows(batch)
        return ClassificationBatchResult(index, predictions, list(rows), list(failed), progress)

    return _drive(batches, should_cancel, total_items, on_progress, step, make)


def embed_batches(model,
                  batches: Iterable,
                  total_items: Optional[int] = None,
                  should_cancel: Optional[Callable[[], bool]] = None,
                  on_progress: Optional[Callable[[Progress], None]] = None) -> Iterator[EmbeddingBatchResult]:
    """
    Embed a stream of batches with a re-identification model, yielding one EmbeddingBatchResult per batch.

    Arguments and behaviour as detect_batches(). Build the batches with iter_manifest_batches(...,
    crop=True, normalize=<the model's mean and std>), as extract_reid_embeddings() does.
    """
    def step(batch):
        return None if batch is None else embed_batch(model, batch)

    def make(index, embeddings, batch, failed, progress):
        return EmbeddingBatchResult(index, embeddings, _batch_rows(batch), list(failed), progress)

    return _drive(batches, should_cancel, total_items, on_progress, step, make)
