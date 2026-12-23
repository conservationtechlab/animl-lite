"""
Utility functions for handling datetime operations, including timezone management and timestamp formatting.
"""
import logging
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

# The one format device times and file dates are written out in
TIME_FORMAT = '%Y-%m-%d %H:%M:%S'

# Formats cameras write their times in, tried after TIME_FORMAT
INPUT_FORMATS = ('%Y:%m:%d %H:%M:%S', '%d-%m-%Y %H:%M', '%Y/%m/%d %H:%M:%S')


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
