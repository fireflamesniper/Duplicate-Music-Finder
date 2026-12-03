"""Duplicate Music Finder - finds duplicate audio files by acoustic fingerprint.

Requires: Python 3.9+, numpy, and ffmpeg/ffprobe (on PATH or in C:\\ffmpeg\\bin).
"""
import ctypes
import json
import os
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from tkinter import filedialog, messagebox, ttk

import numpy as np

AUDIO_EXTS = {".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".wma",
              ".aiff", ".aif", ".alac", ".ape", ".wv", ".mka", ".mp4", ".webm"}
LOSSLESS_CODECS = {"flac", "alac", "ape", "wavpack", "tta", "truehd", "mlp"}
SR = 5512            # fingerprint sample rate
FRAME = 2048
HOP = 256            # ~46 ms per sub-fingerprint
MAX_SECONDS = 180    # analyse the first 3 minutes of each file
MIN_OVERLAP = 200    # frames (~9 s) needed to call two files a match
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def find_tool(name):
    p = shutil.which(name)
    if p:
        return p
    for c in (rf"C:\ffmpeg\bin\{name}.exe",
              os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.exe")):
        if os.path.isfile(c):
            return c
    return None


FFMPEG, FFPROBE = find_tool("ffmpeg"), find_tool("ffprobe")

DATA_DIR = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "DuplicateMusicFinder")
SCAN_FILE = os.path.join(DATA_DIR, "last_scan.json")
IGNORE_FILE = os.path.join(DATA_DIR, "ignored_groups.json")
EXCLUDE_FILE = os.path.join(DATA_DIR, "excluded_folders.json")


def path_key(p):
    return os.path.normcase(os.path.abspath(p))


def read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


class ExcludedFolders:
    """Folders the scanner skips, together with everything inside them."""

    def __init__(self):
        self.folders = [os.path.normpath(f) for f in read_json(EXCLUDE_FILE, []) if isinstance(f, str)]
        self._rebuild()

    def _rebuild(self):
        self.keys = [path_key(f).rstrip("\\/") for f in self.folders]

    def contains(self, path):
        k = path_key(path)
        return any(k == e or k.startswith(e + os.sep) for e in self.keys)

    def add(self, folder):
        folder = os.path.normpath(folder)
        if path_key(folder) in self.keys:
            return False
        self.folders.append(folder)
        self.folders.sort(key=str.lower)
        self._rebuild()
        write_json(EXCLUDE_FILE, self.folders)
        return True

    def remove(self, folder):
        self.folders = [f for f in self.folders if f != folder]
        self._rebuild()
        write_json(EXCLUDE_FILE, self.folders)

    def copy(self):
        c = ExcludedFolders.__new__(ExcludedFolders)
        c.folders = list(self.folders)
        c._rebuild()
        return c


class IgnoreList:
    """Groups of files the user marked as 'not the same'. Any two files in one
    ignored group are never reported as duplicates of each other again."""

    def __init__(self):
        self.groups = [g for g in read_json(IGNORE_FILE, []) if isinstance(g, list)]
        self._rebuild()

    def _rebuild(self):
        self.member = {}
        for gi, g in enumerate(self.groups):
            for p in g:
                self.member.setdefault(path_key(p), set()).add(gi)

    def ignored(self, a, b):
        ga, gb = self.member.get(path_key(a)), self.member.get(path_key(b))
        return bool(ga and gb and ga & gb)

    def add(self, paths):
        self.groups.append(list(paths))
        self._rebuild()
        write_json(IGNORE_FILE, self.groups)

    def remove(self, index):
        del self.groups[index]
        self._rebuild()
        write_json(IGNORE_FILE, self.groups)

    def snapshot(self):
        c = IgnoreList.__new__(IgnoreList)
        c.groups = [list(g) for g in self.groups]
        c._rebuild()
        return c


# ---------------------------------------------------------------- analysis
def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json",
                          "-show_format", "-show_streams", "-select_streams", "a:0", path],
                         capture_output=True, creationflags=NO_WINDOW, timeout=60)
    info = json.loads(out.stdout or b"{}")
    st = (info.get("streams") or [{}])[0]
    fmt = info.get("format", {})
    codec = st.get("codec_name", "?")
    duration = float(st.get("duration") or fmt.get("duration") or 0)
    sr = int(st.get("sample_rate") or 0)
    ch = int(st.get("channels") or 0)
    bits = int(st.get("bits_per_raw_sample") or st.get("bits_per_sample") or 0)
    br = int(st.get("bit_rate") or fmt.get("bit_rate") or 0)
    size = os.path.getsize(path)
    if not br and duration:
        br = int(size * 8 / duration)
    lossless = codec in LOSSLESS_CODECS or codec.startswith("pcm_")
    if lossless:
        bits = bits or 16
        quality = 100000 + sr * bits * max(ch, 1) / 1000.0
    else:
        quality = br / 1000.0
    return dict(path=path, codec=codec, duration=duration, sample_rate=sr, channels=ch,
                bits=bits, bitrate=br, size=size, lossless=lossless, quality=quality)


_edges = np.geomspace(300, 2000, 34)
_bins = np.fft.rfftfreq(FRAME, 1.0 / SR)
_band_idx = np.searchsorted(_bins, _edges)
_window = np.hanning(FRAME).astype(np.float32)
_weights = (np.uint64(1) << np.arange(32, dtype=np.uint64))


def fingerprint(path):
    out = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-t", str(MAX_SECONDS),
                          "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True, creationflags=NO_WINDOW, timeout=300)
    x = np.frombuffer(out.stdout, dtype=np.int16).astype(np.float32)
    if len(x) < FRAME * 4:
        return None
    n = 1 + (len(x) - FRAME) // HOP
    frames = np.lib.stride_tricks.as_strided(x, (n, FRAME), (x.strides[0] * HOP, x.strides[0]))
    spec = np.abs(np.fft.rfft(frames * _window, axis=1)) ** 2
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(spec, axis=1)], axis=1)
    bands = cs[:, _band_idx[1:]] - cs[:, _band_idx[:-1]]           # (n, 33)
    d = bands[:, :-1] - bands[:, 1:]                               # (n, 32)
    bits = (d[1:] - d[:-1]) > 0
    return (bits.astype(np.uint64) @ _weights).astype(np.uint32)


def popcount32(a):
    return np.unpackbits(a.view(np.uint8)).reshape(-1, 32).sum(1)


def ber_at(fa, fb, off):
    """Bit error rate when fa[i] aligns with fb[i - off]."""
    a0, b0 = max(0, off), max(0, -off)
    n = min(len(fa) - a0, len(fb) - b0)
    if n < MIN_OVERLAP:
        return None
    x = np.bitwise_xor(fa[a0:a0 + n], fb[b0:b0 + n])
    return popcount32(x).sum() / (32.0 * n)


def align(fa, fb):
    """Return (similarity %, offset) for two fingerprints, or (0, None)."""
    ub, ib = np.unique(fb, return_index=True)
    pos = np.searchsorted(ub, fa)
    pos[pos >= len(ub)] = 0
    hit = ub[pos] == fa
    offsets = np.nonzero(hit)[0] - ib[pos[hit]]
    cands = []
    if len(offsets):
        vals, counts = np.unique(offsets, return_counts=True)
        cands = list(vals[np.argsort(counts)[::-1][:5]])
    cands.append(0)
    best = None
    for c in cands:
        for o in range(int(c) - 2, int(c) + 3):
            b = ber_at(fa, fb, o)
            if b is not None and (best is None or b < best[0]):
                best = (b, o)
    if best is None:
        return 0.0, None
    return max(0.0, 1.0 - 2.0 * best[0]) * 100.0, best[1]


def candidate_pairs(fps):
    """Pairs of file ids that share several identical sub-fingerprints."""
    ids = [i for i, f in fps.items() if f is not None]
    if len(ids) < 2:
        return set()
    hashes = np.concatenate([fps[i] for i in ids])
    owners = np.concatenate([np.full(len(fps[i]), i, dtype=np.int32) for i in ids])
    keep = (hashes != 0) & (hashes != 0xFFFFFFFF)
    hashes, owners = hashes[keep], owners[keep]
    order = np.argsort(hashes, kind="stable")
    hashes, owners = hashes[order], owners[order]
    starts = np.flatnonzero(np.r_[True, hashes[1:] != hashes[:-1]])
    ends = np.r_[starts[1:], len(hashes)]
    multi = (ends - starts) > 1
    counts = {}
    for s, e in zip(starts[multi], ends[multi]):
        files = np.unique(owners[s:e])
        if len(files) < 2 or len(files) > 40:
            continue
        fl = files.tolist()
        for a in range(len(fl)):
            for b in range(a + 1, len(fl)):
                k = (fl[a], fl[b])
                counts[k] = counts.get(k, 0) + 1
    return {k for k, v in counts.items() if v >= 3}


SIM_FLOOR = 10   # lowest similarity a scan records; the GUI filter can go down to this


def build_groups(meta, pairs, min_sim, ignore):
    """Group files linked by pairs with similarity >= min_sim, never joining
    files the ignore list says differ. Returns [(best_id, [(id, sim_vs_best), ...]), ...]."""
    parent, comp = {}, {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    links = sorted(((s, a, b) for (a, b), s in pairs.items()
                    if s >= min_sim and a in meta and b in meta), reverse=True)
    for s, a, b in links:
        if ignore.ignored(meta[a]["path"], meta[b]["path"]):
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        ca, cb = comp.get(ra, [ra]), comp.get(rb, [rb])
        if ignore.groups and any(ignore.ignored(meta[x]["path"], meta[y]["path"]) for x in ca for y in cb):
            continue
        parent[ra] = rb
        comp[rb] = ca + cb
        comp.pop(ra, None)
    result = []
    for members in comp.values():
        best = max(members, key=lambda i: (meta[i]["quality"], meta[i]["duration"], meta[i]["size"]))
        rows = []
        for i in members:
            if i == best:
                rows.append((i, 100.0))
                continue
            s = pairs.get((min(i, best), max(i, best)))
            if s is None:   # not compared directly with the best copy: use its strongest link in the group
                s = max(pairs.get((min(i, j), max(i, j)), 0.0) for j in members if j != i)
            rows.append((i, s))
        rows.sort(key=lambda r: (r[0] != best, -r[1]))
        result.append((best, rows))
    result.sort(key=lambda g: os.path.basename(meta[g[0]]["path"]).lower())
    return result


# ---------------------------------------------------------------- helpers
def fmt_size(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}" if u != "B" else f"{n} B"
        n /= 1024


def fmt_dur(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


def fmt_quality(m):
    if m["lossless"]:
        return f"Lossless {m['bits']}-bit"
    return f"{round(m['bitrate'] / 1000)} kbps"


def recycle(paths):
    """Send files to the Windows Recycle Bin. Returns True on success."""
    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
                    ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                    ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]
    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 4, 0x10, 0x40, 0x400
    op = SHFILEOPSTRUCTW(None, FO_DELETE, "\0".join(paths) + "\0\0", None,
                         FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI,
                         False, None, None)
    return ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)) == 0


# ---------------------------------------------------------------- GUI
class App(tk.Tk):
    COLS = ("check", "similarity", "quality", "format", "samplerate", "duration", "size",
            "difference", "path")

    def __init__(self):
        super().__init__()
        self.title("Duplicate Music Finder")
        self.geometry("1350x720")
        self.minsize(900, 450)
        self.q = queue.Queue()
        self.meta, self.groups, self.checked = {}, [], set()
        self.pairs = {}          # (id_a, id_b) -> similarity %, everything >= SIM_FLOOR
        self._filter_job = None
        self.item_file = {}
        self.cancel = threading.Event()
        self.ignore = IgnoreList()
        self.excluded = ExcludedFolders()
        self.scan_folder = ""
        self._build()
        self.after(100, self._poll)
        if not (FFMPEG and FFPROBE):
            messagebox.showerror("ffmpeg missing",
                                 "ffmpeg and ffprobe are required.\nInstall ffmpeg and add it to PATH.")
        if os.path.isfile(SCAN_FILE):
            self.after(300, self._offer_previous)

    def _build(self):
        menubar = tk.Menu(self)
        fm = tk.Menu(menubar, tearoff=0)
        fm.add_command(label="Choose folder…", command=self._browse)
        fm.add_command(label="Load last saved scan", command=self._load_scan)
        fm.add_command(label="Save scan now", command=lambda: self._save_scan(notify=True))
        fm.add_separator()
        fm.add_command(label="Export results as Text (.txt)…", command=lambda: self._export("txt"))
        fm.add_command(label="Export results as CSV (.csv)…", command=lambda: self._export("csv"))
        fm.add_separator()
        fm.add_command(label="Exit", command=self.destroy)
        menubar.add_cascade(label="File", menu=fm)
        im = tk.Menu(menubar, tearoff=0)
        im.add_command(label="Manage ignored groups…", command=self._manage_ignored)
        menubar.add_cascade(label="Ignore list", menu=im)
        em = tk.Menu(menubar, tearoff=0)
        em.add_command(label="Exclude a folder…", command=self._exclude_browse)
        em.add_command(label="Manage excluded folders…", command=self._manage_excluded)
        menubar.add_cascade(label="Excluded folders", menu=em)
        self.config(menu=menubar)

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Music folder:").pack(side="left")
        self.folder = tk.StringVar()
        ttk.Entry(top, textvariable=self.folder, width=60).pack(side="left", padx=4, fill="x", expand=True)
        ttk.Button(top, text="Browse…", command=self._browse).pack(side="left")
        ttk.Label(top, text="  Min similarity %:").pack(side="left")
        self.min_sim = tk.IntVar(value=60)
        ttk.Spinbox(top, from_=SIM_FLOOR, to=100, textvariable=self.min_sim, width=5).pack(side="left")
        self.min_sim.trace_add("write", lambda *_: self._schedule_filter())
        self.scan_btn = ttk.Button(top, text="Scan", command=self._scan)
        self.scan_btn.pack(side="left", padx=6)
        self.stop_btn = ttk.Button(top, text="Stop", command=self.cancel.set, state="disabled")
        self.stop_btn.pack(side="left")

        bar = ttk.Frame(self, padding=(8, 0))
        bar.pack(fill="x")
        ttk.Label(bar, text="Auto-select:").pack(side="left")
        for txt, mode in (("Lower quality", "quality"), ("Shorter length", "shorter"),
                          ("Smaller size", "smaller"), ("All except best", "notbest")):
            ttk.Button(bar, text=txt, command=lambda m=mode: self._auto(m)).pack(side="left", padx=2)
        ttk.Button(bar, text="Clear selection", command=self._clear).pack(side="left", padx=8)
        self.del_btn = ttk.Button(bar, text="Send selected to Recycle Bin", command=self._delete)
        self.del_btn.pack(side="right")

        mid = ttk.Frame(self, padding=8)
        mid.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(mid, columns=self.COLS, show="tree headings", selectmode="extended")
        heads = {"check": ("✔", 34), "similarity": ("Similarity", 80), "quality": ("Quality", 110),
                 "format": ("Format", 70), "samplerate": ("Sample rate", 95), "duration": ("Length", 70),
                 "size": ("Size", 80), "difference": ("Difference vs best", 330), "path": ("Folder", 300)}
        self.tree.heading("#0", text="File")
        # Columns never stretch: they keep their full width and the horizontal
        # scrollbar (or Shift+mouse wheel) reveals whatever doesn't fit.
        self.tree.column("#0", width=280, minwidth=120, stretch=False)
        for c, (t, w) in heads.items():
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, minwidth=30, stretch=False,
                             anchor="center" if c not in ("difference", "path") else "w")
        self._base_widths = {"#0": 280, "difference": 330, "path": 300}
        vs = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        hs = ttk.Scrollbar(mid, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        mid.rowconfigure(0, weight=1)
        mid.columnconfigure(0, weight=1)
        self.tree.tag_configure("group", background="#e8eef7", font=("Segoe UI", 9, "bold"))
        self.tree.tag_configure("best", foreground="#1a7f37")
        self.tree.tag_configure("checked", background="#fde2e1")
        self.tree.bind("<Button-1>", self._click)
        self.tree.bind("<space>", self._toggle_selected)
        self.tree.bind("<Double-1>", self._play)
        self.tree.bind("<Button-3>", self._context)
        self.tree.bind("<Shift-MouseWheel>", self._hscroll)
        self.tree.bind("<Left>", lambda e: self.tree.xview_scroll(-40, "units") or "break")
        self.tree.bind("<Right>", lambda e: self.tree.xview_scroll(40, "units") or "break")

        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill="x")
        self.progress = ttk.Progressbar(bottom, mode="determinate")
        self.progress.pack(fill="x")
        self.status = tk.StringVar(value="Choose a folder and press Scan. "
                                         "Click the ☐ box (or select rows and press Space) to tick a file; double-click to play; right-click for more.")
        ttk.Label(bottom, textvariable=self.status).pack(anchor="w")

    # ----------------------------------------------------- scanning
    def _browse(self):
        d = filedialog.askdirectory()
        if d:
            self.folder.set(d)

    def _scan(self):
        folder = self.folder.get().strip()
        if not os.path.isdir(folder):
            messagebox.showwarning("Folder", "Please choose a valid folder.")
            return
        if self.excluded.contains(folder):
            messagebox.showwarning("Excluded folder",
                                   "This folder is on the excluded list (or inside an excluded folder), "
                                   "so there is nothing to scan.\n\n"
                                   "Remove it under Excluded folders → Manage excluded folders… to scan it.")
            return
        self.cancel.clear()
        self.scan_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.tree.delete(*self.tree.get_children())
        self.checked.clear()
        self.scan_folder = folder = os.path.normpath(folder)
        threading.Thread(target=self._worker, args=(folder,), daemon=True).start()

    def _worker(self, folder):
        try:
            folder = os.path.normpath(folder)
            excl = self.excluded.copy()
            files, skipped = [], 0
            if not excl.contains(folder):
                for r, dirs, fs in os.walk(folder):
                    kept = [d for d in dirs if not excl.contains(os.path.join(r, d))]
                    skipped += len(dirs) - len(kept)
                    dirs[:] = kept          # don't descend into excluded folders
                    files += [os.path.join(r, f) for f in fs
                              if os.path.splitext(f)[1].lower() in AUDIO_EXTS
                              and not excl.contains(os.path.join(r, f))]
            note = f" Skipped {skipped} excluded folder(s)." if skipped else ""
            self.q.put(("status", f"Found {len(files)} audio files.{note} Analysing…", 0, len(files)))
            meta, fps = {}, {}

            def job(i):
                if self.cancel.is_set():
                    return i, None, None
                try:
                    return i, probe(files[i]), fingerprint(files[i])
                except Exception:
                    return i, None, None

            done = 0
            with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 1)) as ex:
                for i, m, fp in ex.map(job, range(len(files))):
                    done += 1
                    if m is not None:
                        meta[i], fps[i] = m, fp
                    if done % 3 == 0 or done == len(files):
                        self.q.put(("status", f"Analysing {done}/{len(files)}: "
                                              f"{os.path.basename(files[i])}", done, len(files)))
            if self.cancel.is_set():
                self.q.put(("done", "Scan stopped.", {}, {}))
                return
            self.q.put(("status", "Comparing fingerprints…", 0, 1))
            cands = sorted(candidate_pairs(fps))
            sims = {}
            for n, (a, b) in enumerate(cands):
                if self.cancel.is_set():
                    break
                s, _ = align(fps[a], fps[b])
                if s >= SIM_FLOOR:          # keep every plausible match; the filter is applied live
                    sims[(a, b)] = s
                if n % 50 == 0:
                    self.q.put(("status", f"Comparing pair {n}/{len(cands)}…", n, max(1, len(cands))))
            self.q.put(("done", f"Done. {len(files)} files scanned.", meta, sims))
        except Exception as e:
            self.q.put(("done", f"Error: {e}", {}, {}))

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "status":
                    self.status.set(msg[1])
                    self.progress.config(maximum=max(1, msg[3]), value=msg[2])
                else:
                    self.status.set(msg[1])
                    self.progress.config(value=self.progress["maximum"])
                    self.meta, self.pairs = msg[2], msg[3]
                    self.checked.clear()
                    self._regroup()
                    self.status.set(f"{msg[1]} {self._summary()}")
                    if self.meta:
                        self._save_scan()
                    self.scan_btn.config(state="normal")
                    self.stop_btn.config(state="disabled")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ----------------------------------------------------- results
    def _difference(self, m, b, sim):
        parts = []
        if sim >= 99.5:
            parts.append("100% audio match")
        if m["quality"] < b["quality"]:
            parts.append(f"lower quality ({fmt_quality(m)} vs {fmt_quality(b)})")
        elif m["quality"] > b["quality"]:
            parts.append("higher quality")
        if m["codec"] != b["codec"]:
            parts.append(f"{m['codec']} vs {b['codec']}")
        if m["sample_rate"] != b["sample_rate"]:
            parts.append(f"{m['sample_rate']} vs {b['sample_rate']} Hz")
        dd = b["duration"] - m["duration"]
        if abs(dd) >= 0.5:
            parts.append(f"{abs(dd):.1f}s {'shorter' if dd > 0 else 'longer'}")
        ds = b["size"] - m["size"]
        if ds:
            parts.append(f"{fmt_size(abs(ds))} {'smaller' if ds > 0 else 'larger'}")
        return ", ".join(parts) or "identical"

    # ----------------------------------------------------- live similarity filter
    def _threshold(self):
        try:
            return min(100, max(SIM_FLOOR, int(self.min_sim.get())))
        except (tk.TclError, ValueError):
            return None     # user is mid-typing

    def _schedule_filter(self):
        if self._filter_job:
            self.after_cancel(self._filter_job)
        self._filter_job = self.after(250, self._apply_filter)

    def _apply_filter(self):
        self._filter_job = None
        if self._threshold() is None or not self.meta or str(self.scan_btn["state"]) == "disabled":
            return
        self._regroup()
        self.status.set(f"Showing matches ≥ {self._threshold()}%. {self._summary()}")

    def _regroup(self):
        thr = self._threshold()
        self.groups = build_groups(self._visible_meta(), self.pairs, SIM_FLOOR if thr is None else thr,
                                   self.ignore)
        visible = {i for _, rows in self.groups for i, _ in rows}
        self.checked &= visible      # never keep a hidden file ticked for deletion
        self._populate()

    def _visible_meta(self):
        """Scan data minus files inside excluded folders (they come back if un-excluded)."""
        if not self.excluded.keys:
            return self.meta
        return {i: m for i, m in self.meta.items() if not self.excluded.contains(m["path"])}

    def _summary(self):
        vis = self._visible_meta()
        hidden = len({i for p, s in self.pairs.items() if s < (self._threshold() or 0) for i in p if i in vis}
                     - {i for _, rows in self.groups for i, _ in rows})
        return (f"{len(self.groups)} duplicate groups, {sum(len(r) - 1 for _, r in self.groups)} duplicate files"
                + (f" ({hidden} weaker match(es) hidden by the filter)." if hidden else "."))

    def _forget(self, ids):
        """Drop files that no longer exist from the scan data."""
        for i in ids:
            self.meta.pop(i, None)
        self.pairs = {k: s for k, s in self.pairs.items() if k[0] in self.meta and k[1] in self.meta}
        self.checked -= set(ids)

    def _populate(self):
        self.tree.delete(*self.tree.get_children())
        self.item_file.clear()
        for gi, (best, rows) in enumerate(self.groups, 1):
            b = self.meta[best]
            g = self.tree.insert("", "end", iid=f"group{gi - 1}",
                                 text=f"Group {gi}: {os.path.basename(b['path'])}",
                                 values=("", "", "", "", "", "", "", f"{len(rows)} copies", ""),
                                 open=True, tags=("group",))
            for i, sim in rows:
                m = self.meta[i]
                is_best = i == best
                it = self.tree.insert(g, "end", text=("★ " if is_best else "   ") + os.path.basename(m["path"]),
                                      values=("☐", f"{sim:.1f}%", fmt_quality(m), m["codec"],
                                              f"{m['sample_rate']} Hz", fmt_dur(m["duration"]),
                                              fmt_size(m["size"]),
                                              "BEST (kept reference)" if is_best else self._difference(m, b, sim),
                                              os.path.dirname(m["path"])),
                                      tags=("best",) if is_best else ())
                self.item_file[it] = i
        self._refresh_checks()
        self._fit_columns()

    def _fit_columns(self):
        """Widen the File, Difference and Folder columns to fit their longest text."""
        from tkinter import font as tkfont
        f = tkfont.nametofont("TkDefaultFont")
        need = dict(self._base_widths)
        for g in self.tree.get_children():
            items = [g, *self.tree.get_children(g)]
            for it in items:
                indent = 40 if it == g else 60
                need["#0"] = max(need["#0"], f.measure(self.tree.item(it, "text")) + indent)
                for c in ("difference", "path"):
                    need[c] = max(need[c], f.measure(str(self.tree.set(it, c))) + 20)
        for c, w in need.items():
            self.tree.column(c, width=min(w, 1600))

    def _hscroll(self, e):
        self.tree.xview_scroll(-60 if e.delta > 0 else 60, "units")
        return "break"

    def _refresh_checks(self):
        for it, i in self.item_file.items():
            tags = [t for t in self.tree.item(it, "tags") if t != "checked"]
            on = i in self.checked
            if on:
                tags.append("checked")
            self.tree.set(it, "check", "☑" if on else "☐")
            self.tree.item(it, tags=tags)
        n = len(self.checked)
        total = sum(self.meta[i]["size"] for i in self.checked)
        self.del_btn.config(text=f"Send {n} selected to Recycle Bin ({fmt_size(total)})" if n
                            else "Send selected to Recycle Bin")

    def _click(self, e):
        # Only a click on the ☐/☑ checkbox column toggles a file.
        it = self.tree.identify_row(e.y)
        if (it in self.item_file and self.tree.identify_region(e.x, e.y) == "cell"
                and self.tree.identify_column(e.x) == "#1"):
            i = self.item_file[it]
            self.checked.symmetric_difference_update({i})
            self._refresh_checks()

    def _toggle_selected(self, _e=None):
        sel = [self.item_file[it] for it in self.tree.selection() if it in self.item_file]
        if not sel:
            return
        if all(i in self.checked for i in sel):
            self.checked.difference_update(sel)
        else:
            self.checked.update(sel)
        self._refresh_checks()

    def _auto(self, mode):
        for best, rows in self.groups:
            ids = [i for i, _ in rows]
            ms = [self.meta[i] for i in ids]
            if mode == "quality":
                top = max(m["quality"] for m in ms)
                pick = [i for i in ids if self.meta[i]["quality"] < top]
            elif mode == "shorter":
                top = max(m["duration"] for m in ms)
                pick = [i for i in ids if self.meta[i]["duration"] < top - 0.5]
            elif mode == "smaller":
                top = max(m["size"] for m in ms)
                pick = [i for i in ids if self.meta[i]["size"] < top]
            else:
                pick = [i for i in ids if i != best]
            self.checked.update(pick)
            if all(i in self.checked for i in ids):   # never select a whole group
                self.checked.discard(best)
        self._refresh_checks()

    def _clear(self):
        self.checked.clear()
        self._refresh_checks()

    def _play(self, e):
        it = self.tree.identify_row(e.y)
        if it in self.item_file:
            os.startfile(self.meta[self.item_file[it]]["path"])

    def _context(self, e):
        it = self.tree.identify_row(e.y)
        if not it:
            return
        menu = tk.Menu(self, tearoff=0)
        if it in self.item_file:
            path = self.meta[self.item_file[it]]["path"]
            menu.add_command(label="Play", command=lambda: os.startfile(path))
            menu.add_command(label="Open file location",
                             command=lambda: subprocess.Popen(["explorer", "/select,", os.path.normpath(path)]))
            folder = os.path.dirname(path)
            menu.add_command(label="Exclude this file's folder from scans",
                             command=lambda: self._add_exclusion(folder))
            menu.add_separator()
            group_item = self.tree.parent(it)
            keep_i = self.item_file[it]
            menu.add_command(label="Keep this file — move it to the duplicate's folder and recycle the duplicate…",
                             command=lambda: self._keep_and_replace(int(group_item[5:]), keep_i))
            menu.add_separator()
        else:
            group_item = it
        gi = int(group_item[5:])
        menu.add_command(label="Not the same — ignore this group in future scans",
                         command=lambda: self._ignore_group(gi))
        menu.tk_popup(e.x_root, e.y_root)

    def _ask_replace_target(self, keep, others):
        """Dialog: which duplicate to replace, whether to take its name, whether to recycle the rest.
        Returns (target_id, take_name, recycle_rest) or None if cancelled."""
        win = tk.Toplevel(self)
        win.title("Keep file and replace duplicate")
        win.transient(self)
        win.resizable(False, False)
        km = self.meta[keep]
        f = ttk.Frame(win, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Keeping:", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(f, text=f"{km['path']}\n{fmt_quality(km)}, {fmt_dur(km['duration'])}, {fmt_size(km['size'])}"
                  ).pack(anchor="w", padx=(12, 0))
        ttk.Label(f, text="\nMove it into the folder of — and recycle — this duplicate:",
                  font=("Segoe UI", 9, "bold")).pack(anchor="w")
        choice = tk.IntVar(value=others[0])
        for i in others:
            m = self.meta[i]
            ttk.Radiobutton(f, variable=choice, value=i,
                            text=f"{m['path']}\n{fmt_quality(m)}, {fmt_dur(m['duration'])}, {fmt_size(m['size'])}"
                            ).pack(anchor="w", padx=(12, 0), pady=2)
        take_name = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, variable=take_name,
                        text="Rename the kept file to the duplicate's file name (keeps its own extension)"
                        ).pack(anchor="w", pady=(10, 0))
        rest = tk.BooleanVar(value=False)
        if len(others) > 1:
            ttk.Checkbutton(f, variable=rest, text="Also recycle the other duplicates in this group"
                            ).pack(anchor="w")
        result = []
        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=(12, 0))

        def ok():
            result.append((choice.get(), take_name.get(), rest.get()))
            win.destroy()
        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Move && Recycle", command=ok).pack(side="right", padx=6)
        win.grab_set()
        self.wait_window(win)
        return result[0] if result else None

    def _keep_and_replace(self, gi, keep):
        best, rows = self.groups[gi]
        others = [i for i, _ in rows if i != keep]
        if not others:
            return
        picked = self._ask_replace_target(keep, others)
        if not picked:
            return
        target, take_name, recycle_rest = picked
        src = self.meta[keep]["path"]
        dup = self.meta[target]["path"]
        dest_dir = os.path.dirname(dup)
        if take_name:
            name = os.path.splitext(os.path.basename(dup))[0] + os.path.splitext(src)[1]
        else:
            name = os.path.basename(src)
        dest = os.path.join(dest_dir, name)
        to_recycle = [target] + ([i for i in others if i != target] if recycle_rest else [])
        if not os.path.exists(src):
            messagebox.showerror("Move", f"The file to keep no longer exists:\n{src}")
            return
        if not recycle(([self.meta[i]["path"] for i in to_recycle])) and os.path.exists(dup):
            messagebox.showerror("Move", f"Could not send the duplicate to the Recycle Bin:\n{dup}\n\n"
                                         "Nothing was moved.")
            return
        gone = {i for i in to_recycle if not os.path.exists(self.meta[i]["path"])}
        moved_to = src
        if path_key(dest) != path_key(src):
            if os.path.exists(dest):      # some unrelated file already has that name
                base, ext = os.path.splitext(dest)
                n = 2
                while os.path.exists(f"{base} ({n}){ext}"):
                    n += 1
                dest = f"{base} ({n}){ext}"
            try:
                shutil.move(src, dest)
                moved_to = dest
            except OSError as e:
                messagebox.showerror("Move", f"The duplicate was recycled, but moving the kept file failed:\n{e}\n\n"
                                             f"The kept file is still at:\n{src}\n"
                                             "You can restore the duplicate from the Recycle Bin.")
        self.meta[keep]["path"] = moved_to
        self._forget(gone)
        self._regroup()
        self._save_scan()
        self.status.set(f"Kept {os.path.basename(moved_to)} in {os.path.dirname(moved_to)}; "
                        f"recycled {len(gone)} duplicate(s).")

    def _ignore_group(self, gi):
        best, rows = self.groups[gi]
        names = "\n".join("  • " + os.path.basename(self.meta[i]["path"]) for i, _ in rows)
        if not messagebox.askyesno("Ignore group",
                                   f"Mark these files as NOT duplicates of each other?\n\n{names}\n\n"
                                   "They won't be grouped together in future scans. "
                                   "You can undo this from Ignore list → Manage ignored groups."):
            return
        self.ignore.add([self.meta[i]["path"] for i, _ in rows])
        self.checked.difference_update(i for i, _ in rows)
        self._regroup()
        self._save_scan()
        self.status.set("Group added to the ignore list.")

    def _manage_ignored(self):
        win = tk.Toplevel(self)
        win.title("Ignored groups")
        win.geometry("700x400")
        win.transient(self)
        ttk.Label(win, text="Files in each group below are never reported as duplicates of each other.",
                  padding=8).pack(anchor="w")
        tv = ttk.Treeview(win, show="tree")
        tv.pack(fill="both", expand=True, padx=8)

        def fill():
            tv.delete(*tv.get_children())
            for n, g in enumerate(self.ignore.groups):
                p = tv.insert("", "end", iid=str(n), text=f"Ignored group {n + 1} ({len(g)} files)", open=True)
                for f in g:
                    tv.insert(p, "end", text=f)

        def remove():
            sel = {int(s if tv.parent(s) == "" else tv.parent(s)) for s in tv.selection()}
            for n in sorted(sel, reverse=True):
                self.ignore.remove(n)
            fill()

        def clear_all():
            if self.ignore.groups and messagebox.askyesno("Clear", "Remove every ignored group?", parent=win):
                for n in range(len(self.ignore.groups) - 1, -1, -1):
                    self.ignore.remove(n)
                fill()

        btns = ttk.Frame(win, padding=8)
        btns.pack(fill="x")
        ttk.Button(btns, text="Remove selected group", command=remove).pack(side="left")
        ttk.Button(btns, text="Clear all", command=clear_all).pack(side="left", padx=6)
        ttk.Label(btns, text="Changes apply to the next scan.").pack(side="left", padx=10)
        ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")
        fill()

    # ------------------------------------------------------- excluded folders
    def _add_exclusion(self, folder, parent=None):
        if not self.excluded.add(folder):
            messagebox.showinfo("Excluded folders", "That folder is already excluded.", parent=parent or self)
            return False
        self._after_exclusion_change()
        self.status.set(f"Excluded {folder} and everything inside it. {self._summary()}")
        return True

    def _after_exclusion_change(self):
        if self.meta and str(self.scan_btn["state"]) != "disabled":
            self._regroup()

    def _exclude_browse(self, parent=None):
        d = filedialog.askdirectory(title="Choose a folder to exclude from scans",
                                    initialdir=self.folder.get() or None, parent=parent or self)
        if d:
            self._add_exclusion(d, parent)

    def _manage_excluded(self):
        win = tk.Toplevel(self)
        win.title("Excluded folders")
        win.geometry("650x360")
        win.transient(self)
        ttk.Label(win, text="These folders, their subfolders and all files inside them are skipped when scanning.",
                  padding=8).pack(anchor="w")
        frame = ttk.Frame(win)
        frame.pack(fill="both", expand=True, padx=8)
        lb = tk.Listbox(frame, selectmode="extended", activestyle="none")
        sb = ttk.Scrollbar(frame, orient="vertical", command=lb.yview)
        lb.configure(yscrollcommand=sb.set)
        lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        def fill():
            lb.delete(0, "end")
            for f in self.excluded.folders:
                lb.insert("end", f)

        def add():
            self._exclude_browse(parent=win)
            fill()

        def remove():
            for f in [lb.get(n) for n in lb.curselection()]:
                self.excluded.remove(f)
            self._after_exclusion_change()
            fill()

        def clear_all():
            if self.excluded.folders and messagebox.askyesno(
                    "Clear", "Remove every folder from the excluded list?", parent=win):
                for f in list(self.excluded.folders):
                    self.excluded.remove(f)
                self._after_exclusion_change()
                fill()

        btns = ttk.Frame(win, padding=8)
        btns.pack(fill="x")
        ttk.Button(btns, text="Add folder…", command=add).pack(side="left")
        ttk.Button(btns, text="Remove selected", command=remove).pack(side="left", padx=6)
        ttk.Button(btns, text="Clear all", command=clear_all).pack(side="left")
        ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")
        fill()

    # ----------------------------------------------------- save / load / export
    def _save_scan(self, notify=False):
        if not self.meta:
            if notify:
                messagebox.showinfo("Save scan", "There is no scan to save yet.")
            return
        used = {i for p in self.pairs for i in p}
        data = {"version": 2, "folder": self.scan_folder, "min_similarity": self._threshold() or 60,
                "scanned_files": len(self.meta),
                "meta": {str(i): self.meta[i] for i in used},
                "pairs": [[a, b, round(s, 2)] for (a, b), s in self.pairs.items()],
                "groups": [[best, [[i, s] for i, s in rows]] for best, rows in self.groups]}
        try:
            write_json(SCAN_FILE, data)
            if notify:
                messagebox.showinfo("Save scan", "Scan saved. You'll be offered it next time you open the app.")
        except OSError as e:
            messagebox.showerror("Save scan", f"Could not save the scan:\n{e}")

    def _offer_previous(self):
        data = read_json(SCAN_FILE, None)
        if not data or not data.get("groups"):
            return
        if messagebox.askyesno("Load previous scan",
                               f"A previous scan was saved for:\n{data.get('folder') or '(unknown folder)'}\n\n"
                               f"{len(data['groups'])} duplicate group(s).\n\nLoad it?"):
            self._load_scan(data)

    def _load_scan(self, data=None):
        data = data or read_json(SCAN_FILE, None)
        if not data or "groups" not in data:
            messagebox.showinfo("Load scan", "No saved scan was found.")
            return
        meta = {int(k): v for k, v in data["meta"].items()}
        if "pairs" in data:
            pairs = {(min(a, b), max(a, b)): s for a, b, s in data["pairs"]}
        else:   # older saves only stored each file's similarity to its group's best copy
            pairs = {(min(i, best), max(i, best)): s
                     for best, rows in data["groups"] for i, s in rows if i != best}
        self.meta, self.pairs, self.scan_folder = meta, pairs, data.get("folder", "")
        self._forget([i for i, m in meta.items() if not os.path.exists(m["path"])])
        self.folder.set(self.scan_folder)
        self.checked.clear()
        self.min_sim.set(data.get("min_similarity", 60))
        if self._filter_job:
            self.after_cancel(self._filter_job)
            self._filter_job = None
        self._regroup()
        self.status.set(f"Loaded saved scan of {self.scan_folder}: {self._summary()} "
                        "Files deleted since then were left out.")

    def _export(self, kind):
        if not self.groups:
            messagebox.showinfo("Export", "There are no results to export yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=f".{kind}", initialfile=f"duplicate_music.{kind}",
            filetypes=[("Text file", "*.txt")] if kind == "txt" else [("CSV spreadsheet", "*.csv")])
        if not path:
            return
        try:
            if kind == "txt":
                self._export_txt(path)
            else:
                self._export_csv(path)
            self.status.set(f"Exported {len(self.groups)} groups to {path}")
        except OSError as e:
            messagebox.showerror("Export", f"Could not write the file:\n{e}")

    def _export_txt(self, path):
        from datetime import datetime
        lines = ["Duplicate Music Finder results",
                 f"Folder: {self.scan_folder}",
                 f"Exported: {datetime.now():%Y-%m-%d %H:%M}",
                 f"Duplicate groups: {len(self.groups)}", ""]
        for gi, (best, rows) in enumerate(self.groups, 1):
            b = self.meta[best]
            lines.append(f"=== Group {gi}: {os.path.basename(b['path'])} ({len(rows)} copies) ===")
            for i, sim in rows:
                m = self.meta[i]
                tag = "[BEST]" if i == best else "      "
                lines.append(f"{tag} {m['path']}")
                lines.append(f"       Similarity {sim:.1f}% | {fmt_quality(m)} | {m['codec']} | "
                             f"{m['sample_rate']} Hz | {fmt_dur(m['duration'])} | {fmt_size(m['size'])}")
                if i != best:
                    lines.append(f"       Difference: {self._difference(m, b, sim)}")
            lines.append("")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _export_csv(self, path):
        import csv
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Group", "Best", "File", "Similarity %", "Quality", "Format", "Sample rate (Hz)",
                        "Length (s)", "Size (bytes)", "Difference vs best"])
            for gi, (best, rows) in enumerate(self.groups, 1):
                b = self.meta[best]
                for i, sim in rows:
                    m = self.meta[i]
                    w.writerow([gi, "yes" if i == best else "", m["path"], f"{sim:.1f}", fmt_quality(m),
                                m["codec"], m["sample_rate"], f"{m['duration']:.1f}", m["size"],
                                "" if i == best else self._difference(m, b, sim)])

    def _delete(self):
        if not self.checked:
            messagebox.showinfo("Nothing selected", "Select one or more files first.")
            return
        full = [g for g in self.groups if all(i in self.checked for i, _ in g[1])]
        warn = (f"\n\nWARNING: every copy in {len(full)} group(s) is selected — "
                "no version of those songs would be left.") if full else ""
        paths = [self.meta[i]["path"] for i in sorted(self.checked)]
        if not messagebox.askyesno("Recycle files",
                                   f"Send {len(paths)} file(s) "
                                   f"({fmt_size(sum(self.meta[i]['size'] for i in self.checked))}) "
                                   f"to the Recycle Bin?{warn}"):
            return
        recycle(paths)
        gone = {i for i in self.checked if not os.path.exists(self.meta[i]["path"])}
        self._forget(gone)
        self._regroup()
        self._save_scan()
        failed = len(paths) - len(gone)
        self.status.set(f"Moved {len(gone)} file(s) to the Recycle Bin."
                        + (f" {failed} could not be moved." if failed else ""))


if __name__ == "__main__":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()
