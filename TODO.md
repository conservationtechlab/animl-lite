# To do

Planned changes, grouped by area. Remove an item once it's done.

## `build_file_manifest()` for 4.0.0

All changes to animl-lite go into the 4.0.0 release. So far it:

- renames `camera_depth` and the `camera` column to `deployment_depth` and `deployment`;
- reads image times from `DateTimeOriginal`, and takes `exiftool_path`;
- adds `time_raw` (the device's own time string, unchanged) and `time_source` (`exif`, `quicktime` or `file_modified`), and treats an unreadable time such as `0000:00:00 00:00:00` as none;
- adds `filemodified_utc`, the file's modified date as a UTC timestamp;
- adds `duration`, `frame_rate` and `codec` for videos, from exiftool where it has them and OpenCV otherwise;
- logs through `logging` instead of printing;
- returns the files it couldn't read, with the error, when called with `return_skipped=True`;
- skips macOS `._` files;
- builds the DataFrame once, and runs one exiftool process for all videos;
- reports progress to a `progress` callback with a `ManifestProgress`, for listing and then reading the files;
- takes a `file_list` to read instead of walking the folder.

The remaining items would make the manifest more useful to apps that import media from it, such as Project Soar.

### Correctness of times

1. **Read `OffsetTimeOriginal`.** Newer cameras record their UTC offset next to the capture time; when present, it settles the time zone without relying on the caller's clock settings.
2. **Read `SubSecTimeOriginal`.** Bursts often have several shots within one second; sub-seconds keep them in order.

### More metadata

3. **Video size from exiftool.** Videos are still opened with OpenCV for their width and height, which also checks they can be read; with exiftool present, that could be skipped.
4. **EXIF orientation.** A rotated photo's stored width and height are swapped from how it displays, which matters for box coordinates.
5. **Camera make, model and serial number** (standard EXIF fields), to spot a card that mixes two cameras or match files to deployments.
6. **Optional maker notes through exiftool:** the camera's own sequence number, trigger mode and temperature. Sequence numbers help group bursts.
7. **Audio files:** WAV and FLAC, with GUANO metadata, aren't in `VALID_EXTENSIONS`.

### Speed and large folders

8. **Ask exiftool about videos in batches** of, say, 100 files per call instead of one at a time.
9. **Read files in parallel threads,** which helps on network drives and slow card readers.
10. **Optional hashing and file size** in the same pass, to save callers a second walk through the files.

### Smaller fixes

11. **Whole-number width and height:** pandas' nullable `Int64` instead of floats.
12. **Don't silently return a saved manifest.** If `out_file` exists, the function returns it even when the folder has changed; add `refresh=True` or a warning.

## Audio (`audio` branch)

`animl.audio` reads recordings with `soundfile` (WAV and FLAC, any bit depth, one window of a long file at a time) and computes spectrograms in dBFS, with columns on one grid for the whole file so neighbouring windows join with no seam (`audio_info`, `read_audio`, `default_n_fft`, `spectrogram`). Still to do:

1. **Audio in `build_file_manifest()`:** WAV and FLAC in `VALID_EXTENSIONS` (item 7 above), with duration, sample rate and channels from `audio_info`, and the recording time from GUANO metadata, AudioMoth's WAV comment or the file name.
2. **OGG and MP3:** libsndfile reads them; add to `AUDIO_EXTENSIONS` once tried, checking that seeking in MP3 lands on the right sample.
3. **Mel and log frequency scales** as options to `spectrogram`.
4. **Sound detection models** (e.g. BirdNET) through the same audio reading.
