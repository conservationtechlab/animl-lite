"""
Utility functions for handling datetime operations, including timezone management and timestamp formatting.
"""
import logging
import re
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from animl.audio import wav_text_chunks

log = logging.getLogger(__name__)

# The one format device times and file dates are written out in
TIME_FORMAT = '%Y-%m-%d %H:%M:%S'

# Formats cameras write their times in, tried after TIME_FORMAT
INPUT_FORMATS = ('%Y:%m:%d %H:%M:%S', '%d-%m-%Y %H:%M', '%Y/%m/%d %H:%M:%S')

# What each media type's time helper returns when the file holds no time
EMPTY_TIME = {"createdate": None, "time_raw": None, "time_source": None, "time_utc_offset": None}

# Tags holding a video's capture time, best first, with the source each is reported as
VIDEO_TIME_TAGS = (("QuickTime:CreateDate", "quicktime"), ("EXIF:DateTimeOriginal", "exif"))

# AudioMoth's comment, e.g. "Recorded at 21:00:00 24/02/2019 (UTC-5:30) by AudioMoth ..."; day before month
AUDIOMOTH_TIME = re.compile(r"(\d{2}):(\d{2}):(\d{2}) (\d{2})/(\d{2})/(\d{4}) \(UTC(?:([+-])(\d{1,2})(?::(\d{2}))?)?\)")

# A time in a file name, as recorders write them, e.g. 20260701_053000.WAV or SMM01234_20260701_053000.wav
FILENAME_TIME = re.compile(r"(?<!\d)(\d{8}_\d{6})(?!\d)")


def get_timezone(data_timezone: Optional[str] = None) -> tzinfo:
    """
    Get the timezone the data was recorded in, falling back to this computer's.

    Args:
        data_timezone (str): IANA name, e.g. 'America/New_York'; None for the local timezone

    Returns:
        data_tz (tzinfo): the named timezone, or the local one if None or not recognized
    """
    local_tz = datetime.now().astimezone().tzinfo
    if data_timezone is None:
        return local_tz
    try:
        return ZoneInfo(data_timezone)
    except Exception as e:
        # a bad name shouldn't stop a whole manifest
        log.warning("Error with timezone: %s. Defaulting to local timezone.", e)
        return local_tz


def get_modify_date(filepath: str,
                    data_tz: Optional[tzinfo] = None) -> str:
    """
    Get when a file was last modified, as a time in the data's timezone.

    Args:
        filepath (str): the file
        data_tz (tzinfo): timezone to give the time in; None for the local timezone

    Returns:
        modify_date (str): the time as TIME_FORMAT
    """
    # astimezone(None) converts to the local timezone
    return datetime.fromtimestamp(Path(filepath).stat().st_mtime).astimezone(data_tz).strftime(TIME_FORMAT)


def check_time(timestamp: str) -> Optional[str]:
    """
    Rewrite a device time from any format cameras use into TIME_FORMAT.

    Args:
        timestamp (str): the time as found in the file

    Returns:
        timestamp (str): the time as TIME_FORMAT, or None if no format matches (e.g. '0000:00:00 00:00:00')
    """
    # no timezone is attached: device times are wall-clock times and are only reformatted
    for time_format in (TIME_FORMAT, *INPUT_FORMATS):
        try:
            return datetime.strptime(timestamp, time_format).strftime(TIME_FORMAT)
        except ValueError:
            continue
    return None


def image_time(exif) -> dict:
    """
    Get a photo's capture time from its EXIF data.

    Args:
        exif (PIL.Image.Exif): the photo's EXIF data, from Image.getexif()

    Returns:
        time (dict): createdate and time_raw, the time as written; time_source, "exif"; time_utc_offset, None
                     (cameras don't say which timezone their clock is in); all None if the photo has no time
    """
    # DateTimeOriginal (in the Exif sub-IFD) is when the shot was taken; DateTime changes if the file is edited
    taken = exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)
    if not taken:
        return dict(EMPTY_TIME)
    return {**EMPTY_TIME, "createdate": taken, "time_raw": taken, "time_source": "exif"}


def video_time(metadata: dict) -> dict:
    """
    Get a video's capture time from the tags exiftool read from it.

    Args:
        metadata (dict): exiftool's grouped tags for the file, e.g. {"QuickTime:CreateDate": "2024:01:02 03:04:05"}

    Returns:
        time (dict): createdate and time_raw, the time as written; time_source, "quicktime" or "exif";
                     time_utc_offset, None; all None if no tag holds a time
    """
    for tag, source in VIDEO_TIME_TAGS:
        if metadata.get(tag):
            return {**EMPTY_TIME, "createdate": str(metadata[tag]), "time_raw": str(metadata[tag]),
                    "time_source": source}
    return dict(EMPTY_TIME)


def guano_time(guano: Optional[str]) -> Optional[dict]:
    """
    Get a recording's time from its GUANO metadata.

    Args:
        guano (str): the GUANO text, lines of "Key: value"

    Returns:
        time (dict): createdate, the time as written, as TIME_FORMAT; time_raw, the Timestamp value;
                     time_source, "guano"; time_utc_offset, in minutes, if the timestamp gives one;
                     None if there is no readable Timestamp
    """
    if not guano:
        return None
    for line in guano.splitlines():
        key, _, value = line.partition(":")
        if key.strip() != "Timestamp":
            continue
        value = value.strip()
        try:
            # ISO 8601, e.g. 2026-07-01T05:30:00-07:00; the offset is optional
            recorded = datetime.fromisoformat(value)
        except ValueError:
            log.debug("Unreadable GUANO timestamp %r", value)
            return None
        offset = recorded.utcoffset()
        return {"createdate": recorded.strftime(TIME_FORMAT), "time_raw": value, "time_source": "guano",
                "time_utc_offset": None if offset is None else int(offset.total_seconds() // 60)}
    return None


def audiomoth_time(comment: Optional[str]) -> Optional[dict]:
    """
    Get a recording's time from the comment an AudioMoth writes into each file.

    Args:
        comment (str): the WAV file's comment

    Returns:
        time (dict): createdate, the time as written, as TIME_FORMAT; time_raw, the time and its offset as
                     written; time_source, "audiomoth"; time_utc_offset, in minutes; None if the comment
                     holds no time
    """
    found = AUDIOMOTH_TIME.search(comment or "")
    if found is None:
        return None
    hour, minute, second, day, month, year, sign, offset_hours, offset_minutes = found.groups()
    try:
        recorded = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second))
    except ValueError:
        return None
    # "(UTC)" with no offset means the clock was on UTC
    offset = 0 if sign is None else int(offset_hours) * 60 + int(offset_minutes or 0)
    return {"createdate": recorded.strftime(TIME_FORMAT), "time_raw": found.group(0), "time_source": "audiomoth",
            "time_utc_offset": -offset if sign == "-" else offset}


def filename_time(filename: str) -> Optional[dict]:
    """
    Get a recording's time from its file name, as recorders name them, e.g. 20260701_053000.WAV.

    Args:
        filename (str): the file's name

    Returns:
        time (dict): createdate, the time in the name, as TIME_FORMAT; time_raw, that part of the name;
                     time_source, "filename"; time_utc_offset, None, as names don't say; None if the name
                     holds no time
    """
    found = FILENAME_TIME.search(Path(filename).stem)
    if found is None:
        return None
    try:
        recorded = datetime.strptime(found.group(1), "%Y%m%d_%H%M%S")
    except ValueError:
        return None
    return {**EMPTY_TIME, "createdate": recorded.strftime(TIME_FORMAT), "time_raw": found.group(1),
            "time_source": "filename"}


def audio_time(filepath: str) -> dict:
    """
    Get a recording's time from its GUANO metadata, else its AudioMoth comment, else its file name.

    Args:
        filepath (str): the audio file

    Returns:
        time (dict): createdate, time_raw, time_source and time_utc_offset, as the helper that found it
                     gives them; all None if none did
    """
    chunks = wav_text_chunks(filepath)
    return (guano_time(chunks["guano"]) or audiomoth_time(chunks["comment"]) or filename_time(Path(filepath).name)
            or dict(EMPTY_TIME))
