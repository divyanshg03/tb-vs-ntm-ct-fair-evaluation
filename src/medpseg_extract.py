r"""MEDPSeg (MIT, Unicamp; own environment and weights in E:\AI_Models\MEDPSeg; installed with the project team's approval) as a source of neural-net lesion marks:
ground-glass opacity, consolidation, airway and vessel masks for each cached lung crop (E:\BTP_Cache\lung_crops), turned into volume / per-lobe / peripheral-airway features with the lobe labels of
lobe_pass.py. MEDPSeg was trained on COVID-19 CT and has never been checked on TB or NTM: these are machine-made proxies, judged only by the paired within-month AUC (docs/PLAN_V2.md, component H3).
Usage: python medpseg_extract.py <cohort csv in OUTPUT_DIR> [max_patients] [batch size, default 10]
Batches amortise the ~1.5 min model load. Output: output/medpseg_feats/<case>.json (features) and output/medpseg_masks/<case>.npz (uint8 masks in the crop frame, compressed). Resumable.
The two DataLoader worker settings of the installed package were set to 0 (23 spawn workers exhaust the 16 GB of RAM here)."""
import os, sys, json, time, shutil, subprocess
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi
from dotenv import load_dotenv

import paths
CACHE = paths.require_cache()                                                          # cached lung crops (env BTP_CACHE on another machine)
MP_DIR = os.environ.get("MEDPSEG_HOME") or (os.path.join(paths.AI_MODELS, "MEDPSeg") if paths.AI_MODELS else "MEDPSeg")                  # own environment + weights of MEDPSeg
MP_EXE = os.environ.get("MEDPSEG_EXE") or (MP_DIR + (r"\venv\Scripts\medpseg.exe" if os.name == "nt" else "/venv/bin/medpseg"))
IN, OUTM = os.path.join(os.path.dirname(CACHE), "medpseg_in"), os.path.join(os.path.dirname(CACHE), "medpseg_out")
LOBES = {1: "LUL", 2: "LLL", 3: "RUL", 4: "RML", 5: "RLL"}


def read_mask(case, name):
    p = os.path.join(OUTM, f"{case}_{name}.nii.gz")
    return (np.asanyarray(nib.load(p).dataobj).transpose(2, 1, 0) > 0) if os.path.exists(p) else None


def features(case, sp, lobes, m):
    ml = float(np.prod(sp)) / 1000; lung = lobes > 0; lung_ml = float(lung.sum() * ml)
    ggo, cons, air, ves, mlung = (m[k] & lung if (m[k] is not None and k != "lung") else m[k] for k in ("ggo", "consolidation", "airway", "vessel", "lung"))
    les = ggo | cons
    f = dict(mp_lung_dice=float(2 * (mlung & lung).sum() / max(mlung.sum() + lung.sum(), 1)), mp_ggo_ml=float(ggo.sum() * ml), mp_cons_ml=float(cons.sum() * ml), mp_ggo_frac=float(ggo.sum() * ml / lung_ml),
             mp_cons_frac=float(cons.sum() * ml / lung_ml), mp_les_frac=float(les.sum() * ml / lung_ml), mp_airway_ml=float(air.sum() * ml), mp_airway_frac=float(air.sum() * ml / lung_ml),
             mp_vessel_ml=float(ves.sum() * ml), mp_vessel_frac=float(ves.sum() * ml / lung_ml))
    for i, name in LOBES.items():
        lm = lobes == i; f[f"mp_les_frac_{name}"] = float((les & lm).sum() / max(lm.sum(), 1)); f[f"mp_airway_ml_{name}"] = float((air & lm).sum() * ml)
    f["mp_les_upper_share"] = float((les & ((lobes == 1) | (lobes == 3))).sum() / max(les.sum(), 1))
    s = 2; lab, n = ndi.label(les[::s, ::s, ::s]); sizes = np.bincount(lab.ravel())[1:] * ml * s ** 3 if n else np.zeros(0)
    f |= dict(mp_les_n_ge_0p1ml=float((sizes >= 0.1).sum()), mp_les_max_ml=float(sizes.max()) if n else 0.0)
    dist = ndi.distance_transform_edt(lung[::s, ::s, ::s], sampling=(sp[0] * s, sp[1] * s, sp[2] * s)); shell = dist <= 20.0; a_ds = air[::s, ::s, ::s]
    f["mp_airway_periph_frac"] = float((a_ds & shell).sum() / max(a_ds.sum(), 1)); f["mp_les_periph_frac"] = float((les[::s, ::s, ::s] & shell).sum() / max(les[::s, ::s, ::s].sum(), 1))
    return f


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]
    cases = list(pd.read_csv(f"{OUT}/{sys.argv[1]}").case)
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0; B = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    for d in (f"{OUT}/medpseg_feats", f"{OUT}/medpseg_masks"):
        os.makedirs(d, exist_ok=True)
    ready = lambda c: os.path.exists(os.path.join(CACHE, f"{c}.npy")) and os.path.exists(f"{OUT}/lobes_crop/{c}.npz") and os.path.exists(f"{OUT}/lobe_feats/{c}.json")
    todo = [c for c in cases if not os.path.exists(f"{OUT}/medpseg_feats/{c}.json") and ready(c)]
    if limit:
        todo = todo[:limit]
    print(f"medpseg: {len(todo)} patients to do in batches of {B}", flush=True); t0 = time.time(); done = 0; failed = 0
    for b0 in range(0, len(todo), B):
        batch = todo[b0:b0 + B]
        for d in (IN, OUTM):
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)
        meta = {}
        for c in batch:
            vol = np.load(os.path.join(CACHE, f"{c}.npy")); sp = tuple(json.load(open(f"{OUT}/lobe_feats/{c}.json"))["spacing"]); meta[c] = sp; dz, dy, dx = sp
            nib.save(nib.Nifti1Image(np.ascontiguousarray(vol.transpose(2, 1, 0)).astype(np.int16), np.diag([-dx, -dy, dz, 1.0])), os.path.join(IN, f"{c}.nii.gz"))
        t1 = time.time()
        with open(f"{OUT}/medpseg_cli.log", "ab") as fh:
            subprocess.call([MP_EXE, "-i", IN, "-o", OUTM, "--disable_lobe", "--post"], cwd=MP_DIR, stdout=fh, stderr=subprocess.STDOUT)
        for c in batch:
            try:
                m = {k: read_mask(c, k) for k in ("lung", "ggo", "consolidation", "airway", "vessel")}
                if any(v is None for v in m.values()):
                    raise FileNotFoundError("MEDPSeg output missing: " + ", ".join(k for k, v in m.items() if v is None))
                lobes = np.load(f"{OUT}/lobes_crop/{c}.npz")["lobes"]
                f = features(c, meta[c], lobes, m)
                np.savez_compressed(f"{OUT}/medpseg_masks/{c}.tmp.npz", **{k: v.astype(np.uint8) for k, v in m.items()}); os.replace(f"{OUT}/medpseg_masks/{c}.tmp.npz", f"{OUT}/medpseg_masks/{c}.npz")
                json.dump(f, open(f"{OUT}/medpseg_feats/{c}.tmp", "w")); os.replace(f"{OUT}/medpseg_feats/{c}.tmp", f"{OUT}/medpseg_feats/{c}.json"); done += 1
            except Exception as e:
                failed += 1; print(f"{c}: FAILED {type(e).__name__}: {e}", flush=True)
        print(f"[{done}/{len(todo)}] batch of {len(batch)} in {(time.time()-t1)/60:.1f} min ({(time.time()-t1)/len(batch):.0f} s per patient), failed so far {failed} | {(time.time()-t0)/60:.0f} min", flush=True)
    shutil.rmtree(IN, ignore_errors=True); shutil.rmtree(OUTM, ignore_errors=True)
    print(f"medpseg finished: {done} done, {failed} failed", flush=True); sys.exit(3 if failed else 0)
