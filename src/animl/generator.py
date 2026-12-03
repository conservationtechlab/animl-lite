"""
Generators and Dataloaders

Custom generators for training and inference

This version removes torch dependencies from the dataset and dataloader
so the module can be used without requiring PyTorch at runtime.
Images are returned as numpy arrays (C, H, W) with dtype float32 and
values scaled to [0, 1]. Batching is provided by a simple Python generator.
"""
import cv2
import numpy as np
from typing import Tuple, Optional, Sequence, Generator
import pandas as pd
from pathlib import Path
from PIL import Image, ImageFile, ImageOps
from collections import deque
import threading
import queue
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from animl.file_management import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

ImageFile.LOAD_TRUNCATED_IMAGES = True


class ManifestGenerator:
    '''
    Data generator that crops images on the fly, requires relative bbox coordinates,
    i.e. from MegaDetector.

    This class does NOT inherit from torch.utils.data.Dataset. It behaves like a
    sequence/iterable and can be indexed; it returns numpy arrays instead of torch.Tensors.

    Loading is single-threaded by default. num_workers > 0 adds one prefetch thread, which overlaps
    loading with the model but still decodes in one thread. decode_processes > 0 decodes and resizes
    in that many worker processes instead; batches are identical to the serial ones and come out in
    manifest order, with at most max(prefetch_size, decode_processes) batches in flight. Workers use
    the 'spawn' start method, so a script that iterates with decode_processes > 0 must be importable
    without side effects, i.e. start its work under an ``if __name__ == "__main__":`` guard
    (required on Windows and macOS). The pool lives for one iteration and is stopped when the loop
    ends, is left early, raises or the iterator is closed or garbage collected.
    '''
    def __init__(self, 
                 manifest: pd.DataFrame,
                 resize_height: int,
                 resize_width: int,
                 file_col: str = "filepath",
                 crop: bool = True,
                 crop_coord: str = 'relative',
                 normalize: bool = True,
                 letterbox: bool = False,
                 batch_size: int = 16,
                 prefetch_size: int = 2,
                 num_workers: int = 2,
                 dtype: np.dtype = np.float32,
                 quiet: bool = True,
                 decode_processes: int = 0) -> None:

        self.manifest = manifest.reset_index(drop=True)
        self.file_col = file_col
        self.batch_size = batch_size
        self.resize_height = int(resize_height)
        self.resize_width = int(resize_width)
        self.crop = crop
        self.crop_coord = crop_coord
        self.normalize = normalize
        self.letterbox = bool(letterbox)
        self.prefetch_size = max(1, prefetch_size)
        self.num_workers = max(0, num_workers)
        self.decode_processes = max(0, int(decode_processes))
        self.dtype = dtype
        self.quiet = quiet
        
        self._validate_config()
        
        # Memory pools for reuse
        self._img_pool = deque(maxlen=self.prefetch_size * 2)
        self._prefetch_thread = None


    def _validate_config(self) -> None:
        '''Validate file column and cropping configuration'''
    
        if self.file_col not in self.manifest.columns:
            raise ValueError(f"file_col '{self.file_col}' not found in dataframe columns")
        
        if self.crop and not {'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'}.issubset(self.manifest.columns):
            print("Bbox columns not found; disabling cropping")
            self.crop = False
        
        if self.crop_coord not in ['relative', 'absolute']:
            raise ValueError("crop_coord must be 'relative' or 'absolute'")

        if self.resize_width <= 0 or self.resize_height <= 0:
            raise ValueError("resize_width and resize_height must be positive integers")
        
        if 'frame' not in self.manifest.columns:
            self.manifest['frame'] = 0

    def __len__(self) -> int:
        '''Number of batches.'''
        return (len(self.manifest) + self.batch_size - 1) // self.batch_size
    
    def __iter__(self) -> Generator:
        '''Iterate over (batch, failed rows) with optional async prefetching or process pool.'''
        if self.decode_processes > 0:
            return self._iter_with_processes()
        if self.num_workers > 0:
            return self._iter_with_prefetch()
        else:
            return self._iter_single_threaded()
        
    def _iter_single_threaded(self) -> Generator:
        '''Single-threaded batch iteration.'''
        try:
            iterator = range(len(self.manifest))
            if not self.quiet:
                try:
                    from tqdm import tqdm
                    iterator = tqdm(iterator, desc="Loading batches", unit="batch")
                except ImportError:
                    pass
            
            batch_indices = []
            for idx in iterator:
                batch_indices.append(idx)
                
                if len(batch_indices) == self.batch_size or idx == len(self.manifest) - 1:
                    yield self._load_batch(batch_indices)
                    batch_indices = []
        except Exception as e:
            print(f"Error during iteration: {e}")
            raise
    
    def _iter_with_prefetch(self) -> Generator:
        '''Multi-threaded iteration with async prefetching.'''
        # each iteration has its own queue and stop event, so a worker left over from an
        # earlier, interrupted iteration can't put batches into this one
        batch_queue = queue.Queue(maxsize=self.prefetch_size)
        stop_event = threading.Event()
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_worker,
            args=(batch_queue, stop_event),
            daemon=True
        )
        self._prefetch_thread.start()
        
        try:
            batch_count = 0
            iterator = range(len(self))
            if not self.quiet:
                try:
                    from tqdm import tqdm
                    iterator = tqdm(iterator, desc="Loading batches", unit="batch")
                except ImportError:
                    pass
            
            for _ in iterator:
                # no timeout: a slow batch must not end the iteration, and the worker
                # always puts a batch, the end sentinel or its error
                batch = batch_queue.get()
                if batch is None:  # Sentinel for end
                    break
                if isinstance(batch, Exception):  # error in the worker
                    raise batch
                yield batch
                batch_count += 1
        finally:
            stop_event.set()
            # empty the queue, so a worker waiting to put a batch can see stop_event and finish
            while not batch_queue.empty():
                batch_queue.get_nowait()
            if self._prefetch_thread:
                self._prefetch_thread.join(timeout=5)
    
    def _iter_with_processes(self) -> Generator:
        '''Iteration with decoding and resizing in worker processes.

        Each task is one batch: a slice of the manifest goes to a worker, which builds the batch with
        the same code as the serial path. Tasks are submitted ahead of the consumer, up to a window,
        and results are taken in submission order.'''
        n_rows = len(self.manifest)
        starts = list(range(0, n_rows, self.batch_size))
        if not starts:
            return
        config = dict(resize_height=self.resize_height, resize_width=self.resize_width,
                      file_col=self.file_col, crop=self.crop, crop_coord=self.crop_coord,
                      normalize=self.normalize, letterbox=self.letterbox,
                      batch_size=self.batch_size, dtype=self.dtype)
        window = max(self.prefetch_size, self.decode_processes)
        pool = ProcessPoolExecutor(max_workers=min(self.decode_processes, len(starts)),
                                   mp_context=multiprocessing.get_context("spawn"))
        try:
            pending = deque()
            submitted = 0

            def submit_next():
                nonlocal submitted
                start = starts[submitted]
                rows = self.manifest.iloc[start:start + self.batch_size]
                pending.append(pool.submit(_load_batch_in_worker, config, start, rows))
                submitted += 1

            while submitted < min(window, len(starts)):
                submit_next()

            iterator = range(len(starts))
            if not self.quiet:
                try:
                    from tqdm import tqdm
                    iterator = tqdm(iterator, desc="Loading batches", unit="batch")
                except ImportError:
                    pass

            for _ in iterator:
                result = pending.popleft().result()
                if submitted < len(starts):
                    submit_next()  # keep the window full while the consumer works on this batch
                yield result
        finally:
            # drop queued work; at most the batches being decoded right now are waited for
            pool.shutdown(wait=True, cancel_futures=True)

    def _prefetch_worker(self, batch_queue: queue.Queue, stop_event: threading.Event) -> None:
        '''Worker thread that prefetches batches.'''
        try:
            batch_indices = []
            for idx in range(len(self.manifest)):
                if stop_event.is_set():
                    return
                
                batch_indices.append(idx)
                
                if len(batch_indices) == self.batch_size or idx == len(self.manifest) - 1:
                    batch_queue.put(self._load_batch(batch_indices))
                    batch_indices = []
            
            batch_queue.put(None)  # Sentinel
        except Exception as e:
            # hand the error to the consumer instead of ending the iteration as if it had finished
            batch_queue.put(e)
    
    def _load_batch(self, indices: list) -> Tuple[Optional[Tuple], list]:
        '''Load a batch of samples, and list the manifest rows that failed to load.'''
        batch_images = []
        batch_filepaths = []
        batch_frames = []
        batch_hw = []
        batch_rows = []
        failed = []
        
        for idx in indices:
            item = self._load_item(idx)
            if item is not None:
                img_arr, filepath, frame, hw = item
                batch_images.append(img_arr)
                batch_filepaths.append(filepath)
                batch_frames.append(frame)
                batch_hw.append(hw)
                batch_rows.append(idx)
            else:
                failed.append(idx)
        
        if not batch_images:
            return None, failed
        
        # Stack into batch arrays
        batch_np = np.stack(batch_images, axis=0)  # (B, C, H, W)
        batch_frames_arr = np.array(batch_frames, dtype=np.int32)
        batch_hw_arr = np.stack(batch_hw, axis=0)
        
        return (batch_np, batch_filepaths, batch_frames_arr, batch_hw_arr, np.array(batch_rows)), failed
    
    def _load_item(self, idx: int) -> Optional[Tuple]:
        '''Load a single item from dataset.'''
        try:
            row = self.manifest.iloc[idx]
            filepath = row[self.file_col]
            frame = int(row.get('frame', 0))
            ext = Path(str(filepath)).suffix.lower()
            
            # Read image or video frame
            if ext in VIDEO_EXTENSIONS:
                img = self._extract_frame(filepath, frame)
                if img is None:
                    return None
            elif ext in IMAGE_EXTENSIONS:
                try:
                    img = Image.open(filepath).convert('RGB')
                except OSError as e:
                    print(f"Cannot open image {filepath}: {e}")
                    return None
            else:
                print(f"Unsupported file type: {filepath}")
                return None
            
            width, height = img.size
            
            # Cropping if requested
            if self.crop:
                img = self._apply_crop(img, row, width, height)
            
            # Resizing
            if self.letterbox:
                img = self._letterbox_resize(img)
            else:
                img = img.resize((self.resize_width, self.resize_height), Image.BILINEAR)
            
            # Convert to numpy array
            img_arr = self._pil_to_numpy(img)
            img.close()
            
            # Normalize
            if isinstance(self.normalize, dict):
                img_arr = self._normalize(
                    img_arr,
                    mean=self.normalize.get("mean", [0.485, 0.456, 0.406]),
                    std=self.normalize.get("std", [0.229, 0.224, 0.225])
                )
            elif self.normalize is False:
                img_arr = img_arr * 255.0
            
            return img_arr, str(filepath), int(frame), np.array((height, width), dtype=np.int32)
        
        except Exception as e:
            print(f"Error loading item {idx}: {e}")
            return None
    
    def _extract_frame(self, filepath: str, frame_num: int) -> Optional[Image.Image]:
        '''Extract frame from video file.'''
        try:
            cap = cv2.VideoCapture(str(filepath))
            if not cap.isOpened():
                print(f"Cannot open video: {filepath}")
                return None
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame_img = cap.read()
            cap.release()
            
            if not ret:
                print(f"Cannot read frame {frame_num} from {filepath}")
                return None
            
            frame_img = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_img)
        except Exception as e:
            print(f"Video extraction error: {e}")
            return None
    
    def _apply_crop(self, img: Image.Image, row: pd.Series, 
                    width: int, height: int) -> Image.Image:
        '''Apply bounding box crop to image.'''
        bbox_x = float(row.get('bbox_x', 0))
        bbox_y = float(row.get('bbox_y', 0))
        bbox_w = float(row.get('bbox_w', 1))
        bbox_h = float(row.get('bbox_h', 1))
        
        if self.crop_coord == 'relative':
            left = width * bbox_x
            top = height * bbox_y
            right = width * (bbox_x + bbox_w)
            bottom = height * (bbox_y + bbox_h)
        else:
            left, top, right, bottom = bbox_x, bbox_y, bbox_x + bbox_w, bbox_y + bbox_h
        
        # Add buffer and clip
        buffer = 0
        left = max(0, int(left) - buffer)
        top = max(0, int(top) - buffer)
        right = min(width, int(right) + buffer)
        bottom = min(height, int(bottom) + buffer)
        
        return img.crop((left, top, right, bottom))
    
    def _letterbox_resize(self, img: Image.Image) -> Image.Image:
        '''Resize with letterboxing to maintain aspect ratio.'''
        width, height = img.size
        target_w, target_h = self.resize_width, self.resize_height
        
        if round((width / height), 2) == round((target_w / target_h), 2):
            return img.resize((target_w, target_h), Image.BILINEAR)
        
        target_ar = target_w / target_h
        src_ar = width / height
        
        if src_ar < target_ar:
            new_width = int(target_ar * height)
            pad_total = max(0, new_width - width)
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            padded = ImageOps.expand(img, border=(pad_left, 0, pad_right, 0), fill=0)
        else:
            new_height = int(width / target_ar)
            pad_total = max(0, new_height - height)
            pad_top = pad_total // 2
            pad_bottom = pad_total - pad_top
            padded = ImageOps.expand(img, border=(0, pad_top, 0, pad_bottom), fill=0)
        
        return padded.resize((target_w, target_h), Image.BILINEAR)
    
    def _pil_to_numpy(self, img: Image.Image) -> np.ndarray:
        '''Convert PIL image to numpy (C, H, W) float32 [0, 1].'''
        arr = np.asarray(img, dtype=self.dtype)  # (H, W, C)
        if arr.ndim == 2:  # Grayscale
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = arr.transpose(2, 0, 1) / 255.0  # (C, H, W), [0, 1]
        return arr
    
    def _normalize(self, img: np.ndarray, 
                   mean: Sequence[float], 
                   std: Sequence[float]) -> np.ndarray:
        '''Normalize image with (img - mean) / std.'''
        mean = np.array(mean, dtype=self.dtype).reshape(3, 1, 1)
        std = np.array(std, dtype=self.dtype).reshape(3, 1, 1)
        return (img - mean) / std


def _load_batch_in_worker(config: dict, start: int, rows: pd.DataFrame) -> Tuple[Optional[Tuple], list]:
    '''Load one batch in a worker process. rows are the manifest rows start, start + 1, ...

    Runs the serial code on the slice, then maps the row positions back to the whole manifest.'''
    loader = ManifestGenerator(rows, num_workers=0, decode_processes=0, **config)
    batch, failed = loader._load_batch(list(range(len(rows))))
    failed = [start + i for i in failed]
    if batch is not None:
        batch = batch[:4] + (batch[4] + start,)
    return batch, failed
