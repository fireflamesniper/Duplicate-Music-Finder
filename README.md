# Duplicate Music Finder

A Windows GUI app that scans a folder and its subfolders for audio files, then finds duplicates by how the audio actually sounds (an acoustic fingerprint). File names and tags are not used.

- **Similarity %** shows how closely the audio matches, comparing each file against the group's best copy.
- For every duplicate it also lists the **quality** (bitrate, or lossless bit depth), **format**, **sample rate**, **length** and **file size**, plus how each one differs from the best copy. A 100% match is still compared on all of these.
- **Best copy** (★) = highest quality, then longest, then largest.
- Click the ☐ box to tick a file. Clicking anywhere else on the row only highlights it. You can also highlight several rows with Shift or Ctrl and press Space to tick them all. The auto-select buttons tick files that are lower quality, shorter, smaller, or every copy except the best.
- **Send selected to Recycle Bin** moves the ticked files to the Recycle Bin, so they can be restored.
- Double-click a file to play it. Right-click to open its location.

## Requirements
- Python 3.9+ with `numpy` (`pip install numpy`)
- ffmpeg and ffprobe on PATH (or in `C:\ffmpeg\bin`)

## Run
Double-click `Run Duplicate Music Finder.bat`, or run `python duplicate_music_finder.py`.

The first 3 minutes of each file are analysed. The "Min similarity %" filter updates the results instantly, with no rescan needed. Raise it to hide weaker matches and see only near-exact copies, or lower it (down to 10%) to show heavily re-encoded copies. Files hidden by the filter are automatically unticked, so they can never be recycled by accident.

The File, Difference and Folder columns widen to fit their full text. To see the columns past the edge of the window, drag the scrollbar at the bottom of the list, hold **Shift** while turning the mouse wheel, or press the **Left / Right** arrow keys. You can also drag the edges of the column headers to resize them.

## Saved scans, ignore list, export
- Every finished scan is saved automatically, and saved again after you recycle files or ignore a group. Next time you open the app, it asks whether to load the previous scan. Files deleted since then are left out. You can also use **File → Load last saved scan** or **File → Save scan now**.
- Right-click a group (or any file in it) and choose **Not the same — ignore this group in future scans**. Those files will never be grouped together again. To undo this, use **Ignore list → Manage ignored groups…**.
- **Excluded folders → Exclude a folder…** adds a folder that scans will skip, together with all its subfolders and files. You can also right-click any file and choose **Exclude this file's folder from scans**. Excluded files disappear from the current results straight away. Manage or remove exclusions under **Excluded folders → Manage excluded folders…**. Files in a folder you un-exclude show up again after the next scan.
- **File → Export results** saves the groups as a readable `.txt` file or a `.csv` file that opens in Excel.
- Saved data lives in `%APPDATA%\DuplicateMusicFinder\` (`last_scan.json`, `ignored_groups.json`).

## Keep a file and replace its duplicate
Right-click the file you want to keep and choose **Keep this file — move it to the duplicate's folder and recycle the duplicate…**. A dialog lets you pick which duplicate to replace (useful when a group has more than 2 copies). You can also:
- rename the kept file to the duplicate's name (it keeps its own extension), and
- recycle the group's other duplicates at the same time.

The duplicate is sent to the Recycle Bin first, then the kept file is moved. If another file already has that name, the moved file gets " (2)" added to its name.
