"""
File Management Module

This module provides functions and classes for managing files and directories.

@ Kyra Swanson 2023
"""
import json
import logging
from dataclasses import dataclass
from pathlib import Path, PosixPath
from datetime import datetime
import pandas as pd
import numpy as np
import PIL
import cv2
import exiftool
import yaml
from typing import Callable, Iterable, Optional, Union

from animl.audio import AUDIO_EXTENSIONS, audio_info
from animl.utils.datetime import (get_timezone, get_modify_date, check_time, image_time, video_time, audio_time,
                                  EMPTY_TIME)

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.ppm'}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".wmv",
                    ".mpg", ".mpeg", ".asf", ".m4v"}
VALID_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

log = logging.getLogger(__name__)

# build_file_manifest reports progress after this many files
PROGRESS_EVERY_FILES = 100


@dataclass(frozen=True)
class ManifestProgress:
    """
    How far build_file_manifest is, reported at the start and end of each stage and every PROGRESS_EVERY_FILES files.

    Attributes:
        stage (str): "listing" while walking the folder, then "reading" while opening each file (only with exif=True)
        files_done (int): media files found so far when listing; files read so far when reading
        files_total (Optional[int]): every file to read when reading; None when listing, as the walk hasn't ended
    """
    stage: str
    files_done: int
    files_total: Optional[int] = None


# Columns build_file_manifest fills from each file when exif=True
EMPTY_DETAILS = {"width": None, "height": None,
                 "duration": None, "frame_rate": None, "codec": None,
                 "sample_rate": None, "channels": None, **EMPTY_TIME}

# Tags exiftool may give a video's length under, in seconds; the container's own figure beats OpenCV's estimate
VIDEO_DURATION_TAGS = ("QuickTime:Duration", "RIFF:Duration", "Composite:Duration")

# Tags for the frame rate and the codec as the file names it; OpenCV reports its decoder's code instead (FMP4 for mp4v)
VIDEO_FRAME_RATE_TAGS = ("QuickTime:VideoFrameRate", "RIFF:VideoFrameRate")
VIDEO_CODEC_TAGS = ("QuickTime:CompressorID", "RIFF:VideoCodec")


def build_file_manifest(image_dir: str,
                        exif: bool = True,
                        out_file: Optional[str] = None,
                        data_timezone: Optional[str] = None,
                        station_depth: Optional[int] = None,
                        deployment_depth: Optional[int] = None,
                        recursive: bool = True,
                        should_cancel: Optional[Callable[[], bool]] = None,
                        exiftool_path: Optional[str] = None,
                        return_skipped: bool = False,
                        progress: Optional[Callable[[ManifestProgress], None]] = None,
                        file_list: Optional[Iterable[Union[str, Path]]] = None):
    """
    Find Image/Video/Audio Files and Gather exif Data.

    Args:
        image_dir (str): directory of files to analyze
        exif (bool): returns date and time info from exif data, defaults to True
        out_file (str): file path to which the dataframe should be saved
        data_timezone (str): timezone of the data, e.g., 'UTC', 'America/New_York', defaults to local timezone if None
                             if you are unsure of the timezone, you can list all with zoneinfo.available_timezones()
        station_depth (int): depth of station directory from the image_dir root in file path, if applicable.
                             For example, if file paths are in the format "image_dir/station/date/file.jpg",
                             station_depth would be 1 (0 indexed). If None, station column will not be created.
        deployment_depth (int): depth of deployment directory from the image_dir root in file path, if applicable.
                            For example, if file paths are in the format "image_dir/station/deployment/date/file.jpg",
                            deployment_depth would be 2 (0 indexed). If None, deployment column will not be created.
        recursive (bool): recursively search through all child directories
        should_cancel (callable): called before every file is listed and before its exif data is read; if it
                                  returns True the run stops and animl.streaming.Cancelled is raised with
                                  partial=None. Nothing is written to out_file for a cancelled run
        exiftool_path (str): the exiftool program used to read video capture times, e.g. a copy bundled with
                             an app; if None, exiftool is looked up on PATH
        return_skipped (bool): if True, also return the files that couldn't be read, which are left out of the
                               manifest
        progress (callable): called with a ManifestProgress at the start and end of each stage, and every 100
                             files in between
        file_list (iterable): files to use instead of walking image_dir, e.g. only those an app hasn't seen
                              before; filtered by extension like a walk's. image_dir is still the root that
                              station_depth and deployment_depth count from, and the listing stage is skipped

    Returns:
        files (pd.DataFrame): one row per readable file. With exif=True it also has:
            width, height: frame size in pixels; empty for audio
            duration: length in seconds, for videos and audio
            frame_rate: for videos
            codec: the video codec, or how audio samples are stored (e.g. "PCM_16")
            sample_rate, channels: for audio
            time_raw: the device's own time string as found in the file, unchanged; empty if it had none
            time_source: where the time came from: "exif", "quicktime", "guano", "audiomoth", "filename" or
                         "file_modified"
            time_utc_offset: minutes from UTC of createdate, for files that state it (GUANO, AudioMoth);
                             empty for the rest, whose clock's timezone the caller must know
            createdate: the device time as '%Y-%m-%d %H:%M:%S'; empty if the file had none
            filemodified_utc: when the file was last modified, as a UTC timestamp
            filemodifydate: the same, as a string in data_timezone
            datetime: createdate, or filemodifydate where there is none
        skipped (pd.DataFrame): only if return_skipped; filepath and error of each file that couldn't be read
    """
    image_dir = Path(image_dir)
    skipped = []
    if check_file(out_file, output_type="Manifest"):
        files = load_data(out_file)
        return (files, pd.DataFrame(skipped, columns=["filepath", "error"])) if return_skipped else files
    if not image_dir.is_dir():
        raise FileNotFoundError(f"The given directory: {image_dir}, does not exist.")

    walking = file_list is None
    files = file_list if not walking else Path(image_dir).rglob("*.*") if recursive else Path(image_dir).glob("*.*")

    # only keep images, videos and audio
    found = []
    if walking and progress is not None:
        progress(ManifestProgress("listing", 0))
    for f in files:
        if should_cancel is not None and should_cancel():
            from animl.streaming import Cancelled  # not at the top: streaming imports this module
            raise Cancelled()
        if Path(f).suffix.lower() not in VALID_EXTENSIONS:
            continue
        # macOS writes "._" files beside each file on cards it has used; they hold only Finder data
        if Path(f).name.startswith("._"):
            log.debug("Skipping macOS metadata file %s", f)
            continue
        found.append(str(f))
        if walking and progress is not None and len(found) % PROGRESS_EVERY_FILES == 0:
            progress(ManifestProgress("listing", len(found)))
    files = found
    if walking and progress is not None:
        progress(ManifestProgress("listing", len(found)))

    # no files found, return empty dataframe
    if not files:
        return (pd.DataFrame(), pd.DataFrame(skipped, columns=["filepath", "error"])) if return_skipped else pd.DataFrame()

    files = pd.DataFrame(files, columns=["filepath"])
    files["filename"] = files["filepath"].apply(lambda x: Path(x).name)
    files["extension"] = files["filepath"].apply(lambda x: Path(x).suffix.lower())

    if station_depth is not None:
        if recursive is False and station_depth >= 1:
            raise ValueError("station_depth must be less than 1 if recursive is False")
        root_depth = len(Path(image_dir).parts) - 1
        station_depth = root_depth + int(station_depth)
        files["station"] = files["filepath"].apply(
            lambda x: Path(x).parts[station_depth] if len(Path(x).parts) > station_depth else None)

    if deployment_depth is not None:
        if recursive is False and deployment_depth >= 1:
            raise ValueError("deployment_depth must be less than 1 if recursive is False")
        root_depth = len(Path(image_dir).parts) - 1
        deployment_depth = root_depth + int(deployment_depth)
        files["deployment"] = files["filepath"].apply(
            lambda x: Path(x).parts[deployment_depth] if len(Path(x).parts) > deployment_depth else None)

    invalid = []

    if exif:
        # one dict per file, made into columns at the end: setting cells one at a time was slow on large folders
        details = []
        # one exiftool process for all videos, starting one per video was most of the time spent on them
        et = None
        exiftool_failed = False
        if progress is not None:
            progress(ManifestProgress("reading", 0, len(files)))
        try:
            for i, (filepath, extension) in enumerate(zip(files["filepath"], files["extension"])):
                # i files are done when the next one starts; the last is reported after the loop
                if progress is not None and i > 0 and i % PROGRESS_EVERY_FILES == 0:
                    progress(ManifestProgress("reading", i, len(files)))
                if should_cancel is not None and should_cancel():
                    from animl.streaming import Cancelled  # not at the top: streaming imports this module
                    raise Cancelled()
                try:
                    if extension in IMAGE_EXTENSIONS:
                        with PIL.Image.open(filepath) as img:
                            detail = {**EMPTY_DETAILS, "width": img.size[0], "height": img.size[1],
                                      **image_time(img.getexif())}
                    elif extension in AUDIO_EXTENSIONS:
                        # the header only, so a long recording isn't read
                        info = audio_info(filepath)
                        detail = {**EMPTY_DETAILS, "duration": info["duration"], "codec": info["subtype"],
                                  "sample_rate": info["sample_rate"], "channels": info["channels"],
                                  **audio_time(filepath)}
                    else:
                        vid = cv2.VideoCapture(filepath)
                        try:
                            # opening it also checks the video is readable at all
                            if not vid.isOpened():
                                raise ValueError("OpenCV could not open the video")
                            frame_rate = vid.get(cv2.CAP_PROP_FPS)
                            frame_count = vid.get(cv2.CAP_PROP_FRAME_COUNT)
                            fourcc = int(vid.get(cv2.CAP_PROP_FOURCC))
                            # four characters packed into an int, e.g. "avc1"; 0 when OpenCV doesn't know
                            codec = "".join(chr((fourcc >> 8 * j) & 0xFF) for j in range(4)).strip("\x00 ") or None
                            detail = {**EMPTY_DETAILS,
                                      "width": int(vid.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                      "height": int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                      # OpenCV's frame count is an estimate for some containers; exiftool's replaces it
                                      "duration": frame_count / frame_rate if frame_rate > 0 and frame_count > 0 else None,
                                      "frame_rate": frame_rate if frame_rate > 0 else None, "codec": codec}
                        finally:
                            vid.release()
                except Exception as e:
                    log.warning("Skipping %s: %s", filepath, e)
                    skipped.append((filepath, str(e)))
                    invalid.append(i)
                    details.append({})
                    continue
                # for videos try to get the time from exiftool, falling back to filemodifydate
                if extension in VIDEO_EXTENSIONS and not exiftool_failed:
                    try:
                        if et is None:
                            et = exiftool.ExifToolHelper(executable=exiftool_path)
                        # grouped, numeric tags (pyexiftool's -G -n)
                        metadata = et.get_metadata(filepath)[0]
                        detail.update(video_time(metadata))
                        # the file's own duration and frame rate beat OpenCV's estimates
                        for column, tags in (("duration", VIDEO_DURATION_TAGS), ("frame_rate", VIDEO_FRAME_RATE_TAGS)):
                            for tag in tags:
                                if isinstance(metadata.get(tag), (int, float)) and metadata[tag] > 0:
                                    detail[column] = float(metadata[tag])
                                    break
                        # get codec
                        for tag in VIDEO_CODEC_TAGS:
                            if isinstance(metadata.get(tag), str) and metadata[tag].strip():
                                detail["codec"] = metadata[tag].strip()
                                break
                    except Exception:
                        # exiftool missing: say so once, not for every video
                        if et is None or not et.running:
                            exiftool_failed = True
                            log.warning("exiftool could not be run (exiftool_path=%r, else looked up on PATH), so "
                                        "videos are dated by when their files were last modified", exiftool_path)
                        else:
                            log.warning("exiftool could not read %s; it is dated by when the file was last "
                                        "modified", filepath)
                details.append(detail)
        finally:
            if et is not None and et.running:
                et.terminate()
        if progress is not None:
            progress(ManifestProgress("reading", len(files), len(files)))
        details = pd.DataFrame(details, index=files.index, columns=list(EMPTY_DETAILS))
        files = pd.concat([files, details], axis=1)

        # file dates are given in the timezone the cameras were set to
        data_tz = get_timezone(data_timezone)

        # files dropped below as invalid have no path to stat
        readable = ~files.index.isin(invalid)
        files.loc[readable, "filemodifydate"] = files.loc[readable, "filepath"].apply(get_modify_date, data_tz=data_tz)
        # a true instant, unlike the device times, so callers needn't stat the file again
        files.loc[readable, "filemodified_utc"] = pd.to_datetime(
            files.loc[readable, "filepath"].apply(lambda x: Path(x).stat().st_mtime), unit="s", utc=True)

        # convert multiple string formats to datetime; a time that can't be read (e.g. 0000:00:00) counts as none
        files['createdate'] = files['createdate'].replace(r'^\s*$', None, regex=True)
        files["createdate"] = files['createdate'].apply(lambda x: check_time(x) if isinstance(x, str) else None)
        no_time = files["createdate"].isna()
        files.loc[no_time, "time_raw"] = None
        files.loc[no_time, "time_utc_offset"] = None
        files.loc[no_time, "time_source"] = "file_modified"
        # select createdate if not none, else choose filemodify date
        files["datetime"] = files["createdate"].fillna(files["filemodifydate"])

    files = files.drop(index=invalid).reset_index(drop=True)

    if out_file:
        save_data(files, out_file)

    return (files, pd.DataFrame(skipped, columns=["filepath", "error"])) if return_skipped else files


class WorkingDirectory():
    """
    Set Working Directory and save file global variables.

    Constructor requires root working_directory
    """
    # pylint: disable=too-many-instance-attributes
    def __init__(self, working_dir):
        if not isinstance(working_dir, PosixPath):
            working_dir = Path(working_dir)  # OS-agnostic path
        if not working_dir.is_dir():
            raise FileNotFoundError(f"The given directory: {working_dir}, does not exist.")

        self.basedir = working_dir / Path("Animl-Directory/")
        self.linkdir = self.basedir / Path("Sorted/")
        self.visdir = self.basedir / Path("Plots/")

        # Create directories if they do not already exist
        self.basedir.mkdir(exist_ok=True)

        # Assign specific file paths
        self.filemanifest = self.basedir / Path("FileManifest.csv")
        self.imageframes = self.basedir / Path("ImageFrames.csv")
        self.results = self.basedir / Path("Results.csv")
        self.predictions = self.basedir / Path("Predictions.csv")
        self.detections = self.basedir / Path("Detections.csv")
        self.mdraw = self.basedir / Path("MD_Raw.json")

    def activate_visdir(self):
        self.visdir.mkdir(exist_ok=True)

    def activate_linkdir(self):
        self.linkdir.mkdir(exist_ok=True)


def save_data(data: pd.DataFrame,
              out_file: Union[Path, str],
              prompt: bool = True,
              index: bool = False) -> None:
    """
    Save data to given file.

    Args:
        data (pd.DataFrame): the dataframe to be saved
        out_file (Union[Path, str]): full path to save file to
        prompt (bool): prompts the user to confirm overwrite
        index (bool): if True, saves the indices in the output file

    Returns:
        None
    """
    if Path(out_file).is_file() and (prompt is True):
        prompt = "Output file exists, would you like to overwrite? y/n: "
        if input(prompt).lower() != "y":
            return

    if Path(out_file).parent.exists():
        data.to_csv(out_file, index=index)
    else:
        raise AssertionError('Cannot save, directory does not exist.')


def load_data(file: Union[Path, str]) -> pd.DataFrame:
    """
    Load .csv File.

    Args:
        file (Union[Path, str]): the full path of the file to load

    Returns:
        data extracted from the file. pd.dataframe form
    """
    if Path(file).suffix.lower() == ".csv":
        return pd.read_csv(file)
    else:
        raise AssertionError("Expecting a .csv file.")


def save_json(data: dict,
              out_file: Union[Path, str],
              prompt: bool = True) -> None:
    """
    Save data to a JSON file.

    Args:
        data (dict): the dictionary to be saved
        out_file (Union[Path, str]): full path to save file to
        prompt (bool): prompt user to confirm overwrite

    Returns:
        None
    """
    if Path(out_file).is_file() and (prompt is True):
        prompt = "Output file exists, would you like to overwrite? y/n: "
        if input(prompt).lower() != "y":
            return
    with open(out_file, 'w') as f:
        json.dump(data, f, indent=4)


def load_json(file: Union[Path, str]) -> dict:
    """
    Load data from a JSON file.

    Args:
        file (Union[Path, str]): the full path of the file to load

    Returns:
        data extracted from the file. dict form
    """
    if Path(file).suffix.lower() == ".json":
        with open(file, 'r') as f:
            return json.load(f)
    else:
        raise AssertionError("Error. Expecting a .json file.")


def save_yaml(data: dict,
              out_file: Union[Path, str],
              prompt: bool = True) -> None:
    """Save data to a YAML file.

    Args:
        data (dict): the dictionary to be saved
        out_file (Union[Path, str]): full path to save file to
        prompt (bool): prompt user to confirm overwrite

    Returns:
        None
    """
    if Path(out_file).is_file() and (prompt is True):
        prompt = "Output file exists, would you like to overwrite? y/n: "
        if input(prompt).lower() != "y":
            return
    with open(out_file, 'w') as f:
        yaml.dump(data, f)


def load_yaml(file: Union[Path, str]) -> dict:
    """Load data from a YAML file.

    Args:
        file (Union[Path, str]): the full path of the file to load
    Returns:
        data extracted from the file. dict form
    """
    if Path(file).suffix.lower() in {".yaml", ".yml"}:
        with open(file, 'r') as f:
            return yaml.safe_load(f)
    else:
        raise AssertionError("Error. Expecting a .yaml or .yml file.")


def save_failed_rows(manifest: pd.DataFrame,
                     failed_rows: list,
                     out_file: Union[Path, str],
                     file_col: str = "filepath") -> None:
    """
    Save the manifest rows that failed to load, or remove an old file if none failed.

    Args:
        manifest (pd.DataFrame): manifest passed to the dataloader
        failed_rows (list): positions in manifest of the rows that failed to load
        out_file (Union[Path, str]): full path to save file to
        file_col (str): column name containing file paths

    Returns:
        None
    """
    if len(failed_rows) > 0:
        failed = manifest.iloc[failed_rows][[file_col, 'frame']].rename(columns={file_col: 'filepath'})
        failed.insert(0, 'row', failed_rows)
        failed.to_csv(out_file, index=False)
    elif Path(out_file).is_file():
        Path(out_file).unlink()


def load_failed_rows(file: Union[Path, str]) -> list:
    """
    Load the manifest rows that failed to load from file.

    Args:
        file (Union[Path, str]): full path to failed rows file

    Returns:
        list of positions of the rows that failed to load, empty if file does not exist
    """
    if not Path(file).is_file():
        return []
    return pd.read_csv(file)['row'].astype(int).tolist()


def check_file(file: Union[Path, str], output_type: Union[Path, str] = None) -> bool:
    """
    Check for files existence and prompt user if they want to load.

    Args:
        file (Union[Path, str]): the full path of the file to check
        output_type (Union[Path, str]): type of output file (e.g., "Manifest", "Detections")

    Returns:
        a boolean indicating whether a file was found and the user wants to load or not
    """

    if file is not None and Path(file).is_file():
        date = datetime.fromtimestamp(Path(file).stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')
        if output_type is None:
            output_type = "Output"
        prompt = f"{output_type} file already exists and was last modified {date}, would you like to load it? y/n: "
        response = input(prompt)
        if response.lower() == "y":
            return True
        elif response.lower() == "n":
            return False
        else:
            print("Invalid input, proceeding without loading file.")
    return False


def class_list_to_dict(class_list: pd.DataFrame,
                       id_col: str = 'id',
                       class_col: str = 'class') -> dict:
    """
    Convert classification or detection class list dataframe to dictionary.

    Args:
        class_list (pd.DataFrame): dataframe with 'class' and 'id' columns
        id_col (str): column name for class ids, defaults to 'id'
        class_col (str): column name for class names, defaults to 'class'

    Returns:
        class_dict (dict): dictionary mapping ids to class names
    """
    if not {class_col, id_col}.issubset(class_list.columns):
        raise ValueError(f"DataFrame must contain '{class_col}' and '{id_col}' columns.")
    return {int(row[id_col]): row[class_col] for _, row in class_list.iterrows()}


def active_times(manifest,
                 file_col: str = "filepath",
                 deployment_depth: int = 0,
                 timestamp_col: str = "datetime") -> pd.DataFrame:
    """
    Get start and stop dates for each deployment folder.

    Args:
        manifest (pd.DataFrame): file manifest dataframe with file paths and timestamps
        deployment_depth (int): directory depth from which to split deployments,
            with 0 being the root of the manifest_dir, defaults to 0
        file_col (str): column in manifest to use for file paths, defaults to "filepath"
        timestamp_col (str): column in manifest to use for timestamps, defaults to "datetime"

    Returns:
        times (pd.DataFrame): list of files with or without file modify dates
    """
    # from manifest file
    if not isinstance(manifest, pd.DataFrame):
        raise ValueError("Manifest must be a pandas DataFrame.")

    if not {file_col}.issubset(manifest.columns):
        raise ValueError(f"DataFrame must contain '{file_col}' filepath column.")

    # get filemodifydate timestamps if dne
    if timestamp_col not in manifest.columns:
        manifest[timestamp_col] = manifest[file_col].apply(lambda x: datetime.fromtimestamp(Path(x).stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S'))

    # get deployment names if dne
    if "deployment" not in manifest.columns:
        root_depth = len(Path(manifest[file_col].iloc[0]).parts) - 1
        deployment_depth = root_depth + int(deployment_depth)
        manifest["deployment"] = manifest[file_col].apply(lambda x: Path(x).parts[deployment_depth])

    times = manifest.groupby("deployment").agg({timestamp_col: ['min', 'max']})

    return times


def sequence_calculation(manifest,
                         station_col: str,
                         sort_columns: list[str] = None,
                         file_col: str = "filepath",
                         timestamp_col: str = "datetime",
                         maxdiff: int = 60):
    """
    Simple sequence calculation based on time differences between consecutive images from the same station.
    Unlike sequence_classification(), does not apply any classification or labeling to the sequences.

    Args:
        - manifest (pd.DataFrame): DataFrame containing image file information,
            including 'file_col' and 'timestamp_col' columns
        - station_col (str): column name in the DataFrame representing the station or camera
        - sort_columns (list[str]): list of columns to sort by before calculating sequences.
                                    Defaults to None, which sorts by station_col and timestamp_col.
        - file_col (str): column name representing the file path. Defaults to "filepath".
        - timestamp_col (str): column name representing the timestamp in format "%Y-%m-%d %H:%M:%S", defaults to "datetime".
        - maxdiff (int): maximum time difference in seconds between consecutive images to be
            considered part of the same sequence. Defaults to 60.
    """
    if not isinstance(station_col, str) or station_col == '':
        raise Exception("'station_col' must be a non-empty string")

    # Sanity check to verify that maxdiff is a positive number
    if not isinstance(maxdiff, (int, float)) or maxdiff < 0:
        raise Exception("'maxdiff' must be a number >= 0")

    if not {file_col}.issubset(manifest.columns):
        raise ValueError(f"DataFrame must contain '{file_col}' column.")

    if not {timestamp_col}.issubset(manifest.columns):
        raise ValueError(f"DataFrame must contain '{timestamp_col}' column.")

    if sort_columns is None:
        sort_columns = [station_col, timestamp_col]

    # convert timestamp column to datetime if it's not already
    manifest[timestamp_col] = pd.to_datetime(manifest[timestamp_col], format="%Y-%m-%d %H:%M:%S")

    # sort by station and timestamp to ensure correct sequence calculation
    sort = manifest.sort_values(by=sort_columns).index
    manifest_sort = manifest.loc[sort].reset_index(drop=True)

    # Initialize sequence placeholder with zeros
    sequence_placeholder = np.zeros(len(manifest_sort))

    i = 0
    s = 0
    while i < len(manifest_sort):
        rows = [i]
        last_index = i+1

        while (last_index < len(manifest_sort) and not pd.isna(manifest_sort.loc[i, timestamp_col]) and
               not pd.isna(manifest_sort.loc[last_index, timestamp_col]) and
               manifest_sort.loc[last_index, station_col] == manifest_sort.loc[i, station_col] and
               (manifest_sort.loc[last_index, timestamp_col] - manifest_sort.loc[i, timestamp_col]).total_seconds() <= maxdiff):
            rows.append(last_index)
            last_index += 1

        sequence_placeholder[np.array(rows)] = int(s)

        i = last_index
        s += 1

    manifest_sort['sequence'] = sequence_placeholder

    return manifest_sort
