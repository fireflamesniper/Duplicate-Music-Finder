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
        self.item_file = {}
        self.cancel = threading.Event()
        self.ignore = IgnoreList()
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
        self.config(menu=menubar)

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Music folder:").pack(side="left")
        self.folder = tk.StringVar()
        ttk.Entry(top, textvariable=self.folder, width=60).pack(side="left", padx=4, fill="x", expand=True)
        ttk.Button(top, text="Browse…", command=self._browse).pack(side="left")
        ttk.Label(top, text="  Min similarity %:").pack(side="left")
        self.min_sim = tk.IntVar(value=60)
        ttk.Spinbox(top, from_=10, to=100, textvariable=self.min_sim, width=5).pack(side="left")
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
        self.tree.column("#0", width=280)
        for c, (t, w) in heads.items():
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center" if c not in ("difference", "path") else "w",
                             stretch=c in ("difference", "path"))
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
        self.cancel.clear()
        self.scan_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.tree.delete(*self.tree.get_children())
        self.checked.clear()
        self.scan_folder = folder = os.path.normpath(folder)
        threading.Thread(target=self._worker, args=(folder, self.min_sim.get(), self.ignore.snapshot()),
                         daemon=True).start()

    def _worker(self, folder, min_sim, ignore):
        try:
            folder = os.path.normpath(folder)
            files = [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs
                     if os.path.splitext(f)[1].lower() in AUDIO_EXTS]
            self.q.put(("status", f"Found {len(files)} audio files. Analysing…", 0, len(files)))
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
                self.q.put(("done", "Scan stopped.", {}, []))
                return
            self.q.put(("status", "Comparing fingerprints…", 0, 1))
            pairs = candidate_pairs(fps)
            parent = {i: i for i in meta}

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            sims, comp = {}, {}
            for n, (a, b) in enumerate(sorted(pairs)):
                if self.cancel.is_set():
                    break
                if ignore.ignored(meta[a]["path"], meta[b]["path"]):
                    continue
                s, _ = align(fps[a], fps[b])
                if s >= min_sim:
                    sims[(a, b)] = s
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        ca, cb = comp.get(ra, [ra]), comp.get(rb, [rb])
                        # don't merge groups if that would rejoin files the user said differ
                        if ignore.groups and any(ignore.ignored(meta[x]["path"], meta[y]["path"])
                                                 for x in ca for y in cb):
                            continue
                        parent[ra] = rb
                        comp[rb] = ca + cb
                        comp.pop(ra, None)
                if n % 50 == 0:
                    self.q.put(("status", f"Comparing pair {n}/{len(pairs)}…", n, max(1, len(pairs))))
            groups = {}
            for i in meta:
                groups.setdefault(find(i), []).append(i)
            result = []
            for members in groups.values():
                if len(members) < 2:
                    continue
                best = max(members, key=lambda i: (meta[i]["quality"], meta[i]["duration"], meta[i]["size"]))
                rows = []
                for i in members:
                    if i == best:
                        rows.append((i, 100.0))
                    else:
                        k = (min(i, best), max(i, best))
                        s = sims.get(k)
                        if s is None:
                            s, _ = align(fps[i], fps[best])
                        rows.append((i, s))
                rows.sort(key=lambda r: (r[0] != best, -r[1]))
                result.append((best, rows))
            result.sort(key=lambda g: os.path.basename(meta[g[0]]["path"]).lower())
            self.q.put(("done", f"Done. {len(files)} files scanned, {len(result)} duplicate groups, "
                                f"{sum(len(r) - 1 for _, r in result)} duplicate files.", meta, result))
        except Exception as e:
            self.q.put(("done", f"Error: {e}", {}, []))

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
                    self.meta, self.groups = msg[2], msg[3]
                    self._populate()
                    if self.groups or self.meta:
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
        rows = [r for r in rows if r[0] not in gone]
        self.checked -= gone
        if len(rows) >= 2:
            self.groups[gi] = (best if best not in gone else keep, rows)
        else:
            del self.groups[gi]
        self._populate()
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
        del self.groups[gi]
        self._populate()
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

    # ----------------------------------------------------- save / load / export
    def _save_scan(self, notify=False):
        if not self.groups and not self.meta:
            if notify:
                messagebox.showinfo("Save scan", "There is no scan to save yet.")
            return
        used = {i for _, rows in self.groups for i, _ in rows}
        data = {"version": 1, "folder": self.scan_folder, "min_similarity": self.min_sim.get(),
                "scanned_files": len(self.meta),
                "meta": {str(i): self.meta[i] for i in used},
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
        groups = []
        for best, rows in data["groups"]:
            rows = [(i, s) for i, s in rows if os.path.exists(meta[i]["path"])]
            rows = [r for r in rows if not any(self.ignore.ignored(meta[r[0]]["path"], meta[o]["path"])
                                               for o, _ in rows if o != r[0])] if self.ignore.groups else rows
            if len(rows) >= 2:
                if best not in {i for i, _ in rows}:
                    best = max((i for i, _ in rows), key=lambda i: (meta[i]["quality"], meta[i]["duration"]))
                groups.append((best, rows))
        self.meta, self.groups, self.scan_folder = meta, groups, data.get("folder", "")
        self.folder.set(self.scan_folder)
        self.min_sim.set(data.get("min_similarity", 60))
        self.checked.clear()
        self._populate()
        self.status.set(f"Loaded saved scan of {self.scan_folder}: {len(groups)} duplicate group(s). "
                        "Files deleted since then were left out. Press Scan to rescan.")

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
        new_groups = []
        for best, rows in self.groups:
            rows = [r for r in rows if r[0] not in gone]
            if len(rows) >= 2:
                new_groups.append((best if best not in gone else rows[0][0], rows))
        self.groups = new_groups
        self.checked -= gone
        self._populate()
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
