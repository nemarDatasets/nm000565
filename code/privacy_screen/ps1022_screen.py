"""Value-free privacy screen of a NEMAR clone: every blob ever committed (all refs) + every annexed object.
Usage: ps1022_screen.py <clone dir> <out.tsv> <out_summary.json>
Writes NO values: per object only format, bytes, what was read, and counts per finding category."""
import os, re, sys, json, struct, zipfile, io, subprocess, collections, hashlib
C, OUT, SUM = sys.argv[1:4]
def git(*a): return subprocess.run(["git", "-C", C, *a], capture_output=True).stdout
CAT = {
 "full_date": re.compile(rb"\b(19|20)\d\d[-/.](0[1-9]|1[0-2])[-/.](0[1-9]|[12]\d|3[01])\b|\b(0[1-9]|[12]\d|3[01])[-/.](0[1-9]|1[0-2])[-/.](19|20)\d\d\b"),
 "clock_time": re.compile(rb"\b([01]\d|2[0-3]):[0-5]\d:[0-5]\d\b"),
 "weekday_stamp": re.compile(rb"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +\d{1,2}\b"),
 "email": re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
 "id_keyword": re.compile(rb"\b(MRN|DOB|date of birth|birthdate|birth date|patient ?name|patient ?id|hospital ?(no|number|id)|SSN|medical record)\b", re.I),
 "long_digit_run": re.compile(rb"(?<![\d.])\d{8,}(?![\d.])"),
}
CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
BENIGN_NUM = [re.compile(x) for x in (rb"-s(\d{8,})--", rb"[Zz]enodo[ ./:_-]+(?:record )?(\d{8,})", rb"records/(\d{8,})", rb"figshare[./]\D{0,20}(\d{8,})", rb"\"size\":\s*(\d{8,})", rb"\"id\":\s*(\d{8,})")]
OWN_DATE = re.compile(rb"\b2026[-/.]1[0-2][-/.]\d\d\b")  # curation dates written by our converters (Oct 2026+)
def lines_of(b, pat):
    return sorted({b.count(b"\n", 0, m.start()) + 1 for m in pat.finditer(b)})[:20]
def count(b, ctx=""):
    r = {}
    n = len(CJK.findall(b.decode("utf-8", "replace")))
    if n: r["cjk_text"] = n
    for k, p in CAT.items():
        if k == "long_digit_run":
            benign = set()
            for bp in BENIGN_NUM: benign |= {m.group(1) for m in bp.finditer(b)}
            allr = [m.group(0) for m in p.finditer(b)]
            n = sum(1 for x in allr if x not in benign)
            if len(allr) - n: r["number_in_storage_key_or_record_id"] = len(allr) - n
            if n: r[k] = n
            continue
        n = len(p.findall(b))
        if k == "full_date":
            own = len(OWN_DATE.findall(b)); 
            if own: r["curation_date_2026"] = own
            n -= own
        if n: r[k] = n
    return r
def mat(b):
    out = {"read": "MAT header (128 B) + all char/string variables"}
    head = b[:128]; r = {}
    if b"Created on:" in head: r["software_save_timestamp"] = 1
    strs = []
    try:
        if b"MATLAB 7.3" in head or b[512:520] == b"\x89HDF\r\n\x1a\n" or b[:8] == b"\x89HDF\r\n\x1a\n":
            import h5py
            with h5py.File(io.BytesIO(b), "r") as f:
                def v(n, o):
                    if isinstance(o, h5py.Dataset):
                        if o.attrs.get("MATLAB_class") == b"char":
                            a = o[()]; strs.append("".join(chr(int(c)) for c in a.ravel() if c).encode("utf-8", "replace"))
                        elif o.dtype.kind in "SO" and o.size < 100000:
                            try: strs.append(repr(o[()]).encode())
                            except Exception: pass
                f.visititems(v)
        else:
            import scipy.io as sio
            m = sio.loadmat(io.BytesIO(b), squeeze_me=False, struct_as_record=True, verify_compressed_data_integrity=False)
            import numpy as np
            def w(x, d=0):
                if d > 12: return
                if isinstance(x, (str, bytes)): strs.append(x.encode() if isinstance(x, str) else x)
                elif isinstance(x, np.ndarray):
                    if x.dtype.kind in "US": strs.extend(str(s).encode() for s in x.flat)
                    elif x.dtype.names: [w(e[f], d+1) for e in x.flat for f in x.dtype.names]
                    elif x.dtype == object: [w(e, d+1) for e in x.flat]
            [w(v) for k, v in m.items() if not k.startswith("__")]
    except Exception as e:
        out["read"] += f"; strings unreadable ({type(e).__name__})"; r["unread"] = 1
    for s in strs:
        for k, n in count(s).items(): r[k] = r.get(k, 0) + n
    out["n_strings"] = len(strs); out["hits"] = r; return out
def bv_eeg(b, path, hdrs):
    h = hdrs.get(path[:-4] + ".vhdr")
    if h is None: return {"read": "binary samples; matching .vhdr not found", "hits": {"unread": 1}}
    nch = int(re.search(rb"NumberOfChannels=(\d+)", h).group(1)); fmt = re.search(rb"BinaryFormat=(\w+)", h).group(1)
    w = {b"IEEE_FLOAT_32": 4, b"INT_16": 2, b"INT_32": 4}.get(fmt)
    ok = w and len(b) % (nch * w) == 0
    return {"read": f"binary sample stream ({fmt.decode()}, {nch} ch): size check = whole samples, no header/trailer space",
            "hits": {} if ok else {"size_mismatch": 1}}
def fif(b):
    try:
        import mne, tempfile
        with tempfile.NamedTemporaryFile(suffix="_ieeg.fif") as t:
            t.write(b); t.flush(); info = mne.io.read_info(t.name, verbose="error")
        r = {}
        if info.get("meas_date") is not None:
            d = info["meas_date"]; r["meas_date_day_or_time_precision"] = int(not (d.day == 1 and d.hour == 0 and d.minute == 0 and d.second == 0))
        for k in ("subject_info", "experimenter", "description", "proj_name", "proj_id", "device_info", "helium_info", "file_id", "meas_id"):
            v = info.get(k)
            if v: r[f"field_present:{k}"] = 1 if not isinstance(v, dict) else len(v)
        si = info.get("subject_info") or {}
        for k in ("first_name", "middle_name", "last_name", "birthday", "his_id"):
            if si.get(k) not in (None, "", 0): r[f"subject_info:{k}"] = 1
        r = {k: v for k, v in r.items() if v}
        return {"read": "FIF measurement info (all tags read by mne.io.read_info)", "hits": r}
    except Exception as e:
        return {"read": f"FIF unreadable ({type(e).__name__})", "hits": {"unread": 1}}
def zip_(b):
    r = collections.Counter(); n = 0; parts = []
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        for i in z.infolist():
            n += 1
            for k, v in count(i.filename.encode()).items(): r["member_name:" + k] += v
            if i.date_time[0] > 1980: r["zip_member_timestamp"] += 1
            d = z.read(i); e = i.filename.lower()
            if e.endswith(".mat"): s = mat(d); parts.append("mat")
            elif e.endswith((".m", ".py", ".txt", ".csv", ".tsv", ".json", ".md", ".r")): s = {"hits": count(d)}; parts.append("text")
            else: s = {"hits": count(d)}; parts.append("bytes")
            for k, v in s["hits"].items(): r[k] += v
    return {"read": f"ZIP: all {n} members read ({dict(collections.Counter(parts))}); member names + timestamps + content", "hits": dict(r)}
def classify(path, b, hdrs):
    e = path.lower()
    if e.endswith(".mat"): return "MAT", mat(b)
    if e.endswith(".zip"): return "ZIP", zip_(b)
    if e.endswith(".eeg"): return "BrainVision .eeg", bv_eeg(b, path, hdrs)
    if e.endswith(".fif"): return "FIF", fif(b)
    if e.endswith(".vhdr"): return "BrainVision .vhdr", {"read": "full text", "hits": count(b)}
    if e.endswith(".vmrk"): return "BrainVision .vmrk", {"read": "full text", "hits": count(b)}
    if e.endswith((".tsv", ".json", ".md", ".txt", ".py", ".m", ".yml", ".csv", ".xfm")) or os.path.basename(e) in ("readme", "changes", ".bidsignore", ".gitignore"):
        h = count(b); loc = []
        for k in ("email", "id_keyword", "full_date", "weekday_stamp", "long_digit_run"):
            if h.get(k): loc.append(k + "@L" + ",".join(map(str, lines_of(b, CAT[k]))))
        return "text", {"read": "full text" + ("; lines: " + " ".join(loc) if loc else ""), "hits": h}
    return "other bytes", {"read": "all bytes pattern-scanned", "hits": count(b)}
# ---- enumerate every (path, blob) in all history; resolve annex pointers to keys
head = set(git("ls-tree", "-r", "--name-only", "HEAD").decode().splitlines())
refs = [r for r in git("for-each-ref", "--format=%(refname)").decode().split() if "git-annex" not in r and "synced" not in r]
content_objs = {ln.split(" ", 1)[0] for ln in git("rev-list", "--objects", *refs).decode().splitlines()}
objs = collections.OrderedDict()
for ln in git("rev-list", "--objects", "--all").decode().splitlines():
    sp = ln.split(" ", 1)
    if len(sp) < 2: continue
    sha, path = sp
    if path.startswith(".git") or git("cat-file", "-t", sha).strip() != b"blob": continue
    objs.setdefault((path, sha), None)
akeys = {}
for (path, sha) in objs:
    raw = git("cat-file", "-p", sha)
    m = re.search(rb"(SHA256E?-s\d+--[0-9a-f]{64}[^\s/]*)", raw[:300]) if len(raw) < 400 else None
    objs[(path, sha)] = m.group(1).decode() if m else None
def annex_bytes(key):
    p = subprocess.run(["git", "-C", C, "annex", "contentlocation", key], capture_output=True, text=True).stdout.strip()
    return open(os.path.join(C, p), "rb").read() if p else None
hdrs = {}
for (path, sha), key in objs.items():
    if path.endswith(".vhdr"):
        b = annex_bytes(key) if key else git("cat-file", "-p", sha)
        if b and path not in hdrs: hdrs[path] = b
rows = []; tot = collections.Counter(); unread = 0
for (path, sha), key in objs.items():
    b = annex_bytes(key) if key else git("cat-file", "-p", sha)
    ident = (key.split("--")[-1][:12] if key else sha[:12])
    if b is None:
        rows.append([path, ident, "annex" if key else "git", "y" if path in head else "n", "?", "", "NOT READ (content unavailable)", "", "UNREAD"]); unread += 1; continue
    if sha not in content_objs and not key:
        rows.append([path, ident, "git-annex branch", "n", "annex bookkeeping log", str(len(b)),
                     "git-annex location/UUID log (repository UUIDs + transfer POSIX times; not dataset content)", "n/a", "BOOKKEEPING"]); continue
    fmt, r = classify(path, b, hdrs)
    hits = r["hits"]; tot.update(hits)
    verdict = "UNREAD" if "unread" in hits else ("REVIEW" if any(k in hits for k in ("email", "id_keyword", "cjk_text", "long_digit_run", "full_date", "weekday_stamp", "meas_date_day_or_time_precision", "size_mismatch")) or any(k.startswith("subject_info:") for k in hits) else "PASS")
    rows.append([path, ident, "annex" if key else "git", "y" if path in head else "n", fmt, str(len(b)), r["read"],
                 ";".join(f"{k}={v}" for k, v in sorted(hits.items())) or "none", verdict])
with open(OUT, "w") as f:
    f.write("path\tobject\tstorage\tin_current_head\tformat\tbytes\twhat_was_read\tfinding_counts\tverdict\n")
    for r in sorted(rows, key=lambda x: (x[3] != "y", x[0])): f.write("\t".join(r) + "\n")
s = {"objects": len(rows), "in_head": sum(r[3] == "y" for r in rows), "history_only": sum(r[3] == "n" for r in rows),
     "unread": unread, "verdicts": dict(collections.Counter(r[8] for r in rows)), "formats": dict(collections.Counter(r[4] for r in rows)),
     "category_totals": dict(tot), "review_rows": [r[0] + " [" + r[1] + "] " + r[7] for r in rows if r[8] not in ("PASS", "BOOKKEEPING")][:200]}
json.dump(s, open(SUM, "w"), indent=1, default=str); print(json.dumps({k: v for k, v in s.items() if k != "review_rows"})); [print("REVIEW", x) for x in s["review_rows"][:80]]
