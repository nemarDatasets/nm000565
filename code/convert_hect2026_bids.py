"""generic-11 (Hect et al. 2026, Zenodo 20599001, CC-BY-4.0) -> BIDS-iEEG DERIVATIVE. batch conversion environment only.
Source: hect2026_neural_lfp.mat = baseline-normalised (z-score, -500..0 ms), repeat-AVERAGED, rating-sorted LFP at 200 Hz,
[nTimepoints x nChannels x nStimuli] per task (gsp = synthetic voices, vl = natural sounds), channels pooled over patients.
Output: one BrainVision float32 run per matrix code x task; each stimulus average is one epoch of nT samples, concatenated in the
authors' order, with events.tsv (onset, stimulus index, rating). Cast to float32 without rescaling. Scale unresolved.
Patient codes are replaced by sub-01..; the code map is NOT written into the tree."""
import os, sys, json, shutil, hashlib
import numpy as np, h5py
SRC, OUT = sys.argv[1:3]  # unpacked source and a new output directory
F = f"{SRC}/hect2026_neural_lfp.mat"; B = f"{SRC}/hect2026_behavioral.mat"
FS = 200.0
def strs(f, ds):
    a = ds[()]
    out = []
    for ref in np.ravel(a, order="F"):
        o = f[ref]
        v = o[()]
        out.append("".join(chr(int(c)) for c in np.ravel(v, order="F") if c) if o.dtype.kind in "uif" else str(v))
    return out, a.shape
def txt(f, k):
    v = f[k][()]; return "".join(chr(int(c)) for c in np.ravel(v, order="F") if c)
os.makedirs(OUT)
rep = {"tasks": {}}
with h5py.File(F, "r") as f, h5py.File(B, "r") as b:
    rep["description"] = txt(f, "description")
    pts_all = set()
    tasks = {}
    for tk, label, rk in (("gsp", "synthvoice", "ratings_gsp_sort"), ("vl", "naturalsound", "ratings_vl_sort")):
        g = f[f"lfp_{tk}"]
        pt, _ = strs(f, g["pt_matrix"])
        roi, rshape = strs(f, g["chan_roi_matrix"])
        roi = np.array(roi, dtype=object).reshape(rshape[::-1], order="C").T if len(rshape) == 2 else np.array(roi)
        t = np.ravel(g["t"][()]) / 1000.0   # source 't' is in ms (-900..2900)
        isL = np.ravel(f[f"is_L_{tk}"][()]).astype(int)
        keep = np.ravel(f[f"kp_{tk}_chans"][()]).astype(int)
        rating = np.ravel(b[rk][()]) if rk in b else None
        tasks[tk] = (label, pt, roi, t, isL, keep, rating)
        pts_all |= set(pt)
        print(tk, "pt", len(pt), "roi", roi.shape, "t", t.shape, t[:2], t[-1], "rating", None if rating is None else rating.shape, flush=True)
    sub = {p: "%02d" % (i + 1) for i, p in enumerate(sorted(pts_all))}
    rep["n_codes"] = len(sub)
    elec = {}   # sub -> {contact: parcel}
    for tk, (label, pt, roi, t, isL, keep, rating) in tasks.items():
        D = f[f"lfp_{tk}/data_matrix"]            # h5 order: [nStim, nChan, nT]
        nS, nC, nT = D.shape
        assert nC == len(pt), (nC, len(pt))
        X = D[()].astype(np.float32)               # values unchanged
        rep["tasks"][tk] = dict(label=label, n_stim=nS, n_chan=nC, n_t=nT, t0_s=float(t[0]), t1_s=float(t[-1]),
                               nan_frac=float(np.isnan(X).mean()))
        pt = np.array(pt)
        for p, s in sub.items():
            idx = np.where(pt == p)[0]
            if idx.size == 0: continue
            d = f"{OUT}/sub-{s}/ieeg"; os.makedirs(d, exist_ok=True)
            stem = f"sub-{s}_task-{label}"
            Y = np.ascontiguousarray(X[:, idx, :].transpose(0, 2, 1).reshape(nS * nT, idx.size))  # samples x chans, multiplexed
            Y.tofile(f"{d}/{stem}_ieeg.eeg")
            lab = [str(roi[0, i]) if roi.ndim == 2 else f"ch{int(i)+1:04d}" for i in idx]
            par = [str(roi[1, i]) if roi.ndim == 2 else "n/a" for i in idx]
            names = [l if lab.count(l) == 1 and l not in ("", "n/a") else f"{l}_c{int(i)+1:04d}" for l, i in zip(lab, idx)]
            for n, pc in zip(names, par): elec.setdefault(s, {})[n] = pc
            with open(f"{d}/{stem}_ieeg.vhdr", "w") as h:
                h.write("Brain Vision Data Exchange Header File Version 1.0\n; convert_hect2026_bids.py: Hect 2026 repeat-averaged z-scored LFP (derivative)\n"
                        f"[Common Infos]\nCodepage=UTF-8\nDataFile={stem}_ieeg.eeg\nMarkerFile={stem}_ieeg.vmrk\nDataFormat=BINARY\n"
                        f"DataOrientation=MULTIPLEXED\nNumberOfChannels={idx.size}\nSamplingInterval={1e6/FS:g}\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n")
                for k, n in enumerate(names): h.write(f"Ch{k+1}={n},,1,n/a\n")
            with open(f"{d}/{stem}_ieeg.vmrk", "w") as h:
                h.write(f"Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nCodepage=UTF-8\nDataFile={stem}_ieeg.eeg\n[Marker Infos]\n")
                for k in range(nS): h.write(f"Mk{k+1}=Stimulus,S{k+1},{k*nT+1},1,0\n")
            with open(f"{d}/{stem}_channels.tsv", "w") as h:
                h.write("name\ttype\tunits\tlow_cutoff\thigh_cutoff\tsampling_frequency\tshared_across_tasks\themisphere\thcpex_parcel\tdescription\n")
                for k, i in enumerate(idx):
                    h.write(f"{names[k]}\tSEEG\tn/a\tn/a\tn/a\t{FS:g}\t{keep[i]}\t"
                            f"{'L' if isL[i] else 'R'}\t{par[k]}\trepeat-averaged LFP (scale unresolved; source column {int(i)+1})\n")
            json.dump({"shared_across_tasks": {'Description': 'Source kp_chans flag for matching a contact across the two tasks within a matrix code. This flag does not measure signal quality.', 'Levels': {'1': 'Present in both tasks', '0': 'Present in one task'}},
                       "hemisphere": {"Description": "Hemisphere flag from the source variable is_L_* (L = left, R = right)."},
                       "hcpex_parcel": {"Description": "Parcel label per contact from the source chan_roi_matrix (second row), as released by the authors."}},
                      open(f"{d}/{stem}_channels.json", "w"), indent=2)
            json.dump({"stimulus_rank": {"Description": "Position of the stimulus in the authors' ascending voice-likeness order."},
                       "voice_likeness_rating": {"Description": "Group voice-likeness rating of the stimulus (source ratings_*_sort)."},
                       "epoch_start_s": {"Description": "Time of the epoch's first sample relative to stimulus onset.", "Units": "s"}},
                      open(f"{d}/{stem}_events.json", "w"), indent=2)
            with open(f"{d}/{stem}_events.tsv", "w") as h:
                h.write("onset\tduration\ttrial_type\tstimulus_rank\tvoice_likeness_rating\tepoch_start_s\n")
                for k in range(nS):
                    rv = "n/a" if rating is None or k >= rating.size else f"{rating[k]:.6g}"
                    h.write(f"{k*nT/FS:.6f}\t{nT/FS:.6f}\tstimulus_average\t{k+1}\t{rv}\t{t[0]:.4f}\n")
            json.dump({"TaskName": label, "SamplingFrequency": FS, "PowerLineFrequency": "n/a", "SoftwareFilters": "n/a",
                       "Manufacturer": "Ripple", "ManufacturersModelName": "Grapevine Nomad R02000", "iEEGReference": "Common average across remaining channels after rejection, before epoch averaging", "RecordingType": "epoched", "EpochLength": nT / FS,
                       "RecordingDuration": nS * nT / FS, "SEEGChannelCount": int(idx.size), "ECOGChannelCount": 0,
                       "Notes": "DERIVATIVE, not raw data: " + rep["description"] + " Each epoch = one stimulus's repeat-average "
                                f"({nT} samples, {t[0]:g}..{t[-1]:g} s rel. stimulus per the source 't' vector), stimuli in the authors' "
                                "rating-sorted order. Units unresolved (n/a in channels.tsv)."},
                      open(f"{d}/{stem}_ieeg.json", "w"), indent=2)
        del X
    for s, cm in elec.items():
        d = f"{OUT}/sub-{s}/ieeg"
        with open(f"{d}/sub-{s}_space-Other_electrodes.tsv", "w") as h:
            h.write("name\tx\ty\tz\tsize\thcpex_parcel\n")
            for n, pc in cm.items(): h.write(f"{n}\tn/a\tn/a\tn/a\tn/a\t{pc}\n")
        json.dump({"hcpex_parcel": {"Description": "Parcel label per contact as released by the authors (no coordinates released)."}},
                  open(f"{d}/sub-{s}_space-Other_electrodes.json", "w"), indent=2)
        json.dump({"iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "n/a",
                   "iEEGCoordinateSystemDescription": "No electrode coordinates are released by the authors; only contact labels and parcel names."},
                  open(f"{d}/sub-{s}_space-Other_coordsystem.json", "w"), indent=2)
    with open(f"{OUT}/participants.tsv", "w") as h:
        h.write("participant_id\n" + "".join(f"sub-{s}\n" for s in sorted(sub.values())))
# Use the release metadata and review it if the inputs or participant counts change.
from pathlib import Path
release = Path(__file__).resolve().parents[1]
for name in ("dataset_description.json", "README.md", "participants.json", "LICENSE"):
    shutil.copyfile(release / name, Path(OUT) / name)
os.makedirs(f"{OUT}/code", exist_ok=True)
shutil.copy(__file__, f"{OUT}/code/")
