# To do

Planned changes, grouped by area. Remove an item once it's done.

## `build_file_manifest()` for 4.0.0

4.0.0 already renames `camera_depth` and the `camera` column to `deployment_depth` and `deployment`, reads image times from `DateTimeOriginal`, and takes `exiftool_path`. These changes would make the manifest more useful to apps that import media from it, such as Project Soar. Start with items 1, 2, 5, 6, 7 and 8.

### Correctness of times

1. **Return the raw device time and where it came from.** Add a column naming the source (`exif`, `quicktime` or `file_modified`), and keep the device's own string unchanged instead of reformatted. Today `datetime` silently mixes device times with file dates, so callers have to know to read `createdate` instead.
2. **Return the file's modified date as a UTC instant.** It's currently converted to a local-time string in `data_timezone`, which drops the offset, so callers have to read the file's date again themselves.
3. **Read `OffsetTimeOriginal`.** Newer cameras record their UTC offset next to the capture time; when present, it settles the time zone without relying on the caller's clock settings.
4. **Read `SubSecTimeOriginal`.** Bursts often have several shots within one second; sub-seconds keep them in order.

### Reporting problems

5. **Use `logging`, not `print`.** Messages then reach the calling app's log file instead of only the console.
6. **Report skipped files instead of dropping them.** Unreadable files (such as `examples/Southwest/error_img.JPG`) vanish from the manifest, so callers can't count or list them. Return them as a second table, or as rows with an `error` column.
7. **Skip macOS `._` files.** SD cards used on a Mac fill up with `._IMG_0001.JPG` files holding only Mac file information; they currently show up as broken images.

### More metadata

8. **Video details from exiftool.** It's already run for each video's time; take width, height, duration, frame rate and codec from the same call, instead of opening every video with OpenCV just for its size.
9. **EXIF orientation.** A rotated photo's stored width and height are swapped from how it displays, which matters for box coordinates.
10. **Camera make, model and serial number** (standard EXIF fields), to spot a card that mixes two cameras or match files to deployments.
11. **Optional maker notes through exiftool:** the camera's own sequence number, trigger mode and temperature. Sequence numbers help group bursts.
12. **Audio files:** WAV and FLAC, with GUANO metadata, aren't in `VALID_EXTENSIONS`.

### Speed and large folders

13. **Build the DataFrame once.** Each file's values are written one cell at a time with `files.loc[i, ...]`, which slows down on folders of 100,000 files; collect plain dicts and build the DataFrame at the end.
14. **Ask exiftool about videos in batches** of, say, 100 files per call instead of one at a time.
15. **A progress callback** alongside `should_cancel`, so an app can show "1,200 of 40,000 files". Optionally read files in parallel threads, which helps on network drives and slow card readers.
16. **Optional hashing and file size** in the same pass, to save callers a second walk through the files.

### Smaller fixes

17. **Whole-number width and height:** pandas' nullable `Int64` instead of floats.
18. **Don't silently return a saved manifest.** If `out_file` exists, the function returns it even when the folder has changed; add `refresh=True` or a warning.
