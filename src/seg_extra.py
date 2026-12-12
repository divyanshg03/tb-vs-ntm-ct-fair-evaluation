r"""Neural-net 'lesion marks' from three TotalSegmentator nnU-Net tasks (weights are fetched by TotalSegmentator into E:\AI_Models\TotalSegmentator; Apache-2.0, no licence number needed):
  lung_nodules                (labels 1 lung, 2 nodules)                                           -> nodule count / volume / size, per lobe
  pleural_pericard_effusion   (1 pleura, 2 pleural effusion, 3 pericardial effusion)               -> effusion volumes (pleural effusion is a TB feature)
  lung_vessels                (1 airway lumen, 2 airway wall, 3 arteries, 4 veins)                 -> airway lumen / wall volumes, peripheral-airway fraction (a bronchiectasis proxy), vessel volumes
They are run on the CACHED lung crops (E:\BTP_Cache\lung_crops) with the lobe labels of lobe_pass.py. These are machine-made proxies trained on other diseases; nobody has checked them against
doctors' outlines of TB or NTM lesions. They are judged only by whether they raise the paired within-month AUC (docs/PLAN_V2.md, component H1).
Usage: python seg_extra.py <cohort csv in OUTPUT_DIR> [tasks: nodules,effusion,vessels] [max_patients]     env DEVICE (gpu|cpu, default gpu), SHARD="k/n", PRIORITY=<csv>
Writes output/seg_extra/<case>.json (features) and <case>.npz (the masks, uint8, compressed). Resumable per patient (skips patients whose json has all requested tasks)."""
import os, sys, time, json, gc, zlib
import paths; paths.set_model_homes()
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi
from dotenv import load_dotenv
from seg_ts_fast import totalsegmentator          # importing seg_ts_fast installs the single-process nnU-Net patch (no worker processes)

import paths                                                          # machine-specific locations (BTP_CACHE, AI_MODELS), see paths.py
CACHE = paths.require_cache()
TASKS = {"nodules": "lung_nodules", "effusion": "pleural_pericard_effusion", "vessels": "lung_vessels"}
KEY = {"nodules": "nod_n", "effusion": "eff_pleural_ml", "vessels": "airway_lumen_ml"}
LOBES = {1: "LUL", 2: "LLL", 3: "RUL", 4: "RML", 5: "RLL"}


def run_task(task, vol, sp, device):
    dz, dy, dx = sp
    img = nib.Nifti1Image(np.ascontiguousarray(vol.transpose(2, 1, 0)), np.diag([-dx, -dy, dz, 1.0]))
    out = totalsegmentator(img, None, task=task, ml=True, quiet=True, device=device, nr_thr_resamp=1, nr_thr_saving=1)
    return np.asanyarray(out.dataobj).astype(np.uint8).transpose(2, 1, 0)


def f_nodules(m, lobes, ml):
    nod = m == 2; lab, n = ndi.label(nod)
    sizes = np.bincount(lab.ravel())[1:] * ml if n else np.zeros(0)
    f = dict(nod_n=float(n), nod_ml=float(nod.sum() * ml), nod_max_ml=float(sizes.max()) if n else 0.0, nod_n_ge_0p5ml=float((sizes >= 0.5).sum()), nod_mean_ml=float(sizes.mean()) if n else 0.0)
    for i, name in LOBES.items():
        f[f"nod_ml_{name}"] = float((nod & (lobes == i)).sum() * ml)
    return f


def f_effusion(m, lobes, ml):
    return dict(eff_pleural_ml=float((m == 2).sum() * ml), eff_pericard_ml=float((m == 3).sum() * ml), eff_pleura_ml=float((m == 1).sum() * ml))


def f_vessels(m, lobes, ml, sp):
    lum, wall, art, vein = [float((m == k).sum() * ml) for k in (1, 2, 3, 4)]
    lung = lobes > 0; lung_ml = float(lung.sum() * ml)
    s = 2; sp_ds = (sp[0] * s, sp[1] * s, sp[2] * s)                                   # distance to the pleura on a 2x down-sampled grid
    dist = ndi.distance_transform_edt(lung[::s, ::s, ::s], sampling=sp_ds)
    shell = dist <= 20.0; vox_ds = float(np.prod(sp_ds)) / 1000
    air_ds = (m == 1)[::s, ::s, ::s]; art_ds = (m == 3)[::s, ::s, ::s]
    f = dict(airway_lumen_ml=lum, airway_wall_ml=wall, artery_ml=art, vein_ml=vein, airway_wall_over_lumen=wall / max(lum, 1e-6), airway_lumen_over_lung=lum / max(lung_ml, 1e-6),
             artery_over_lung=art / max(lung_ml, 1e-6), vein_over_lung=vein / max(lung_ml, 1e-6), airway_over_artery=lum / max(art, 1e-6),
             airway_periph_ml=float((air_ds & shell).sum() * vox_ds), airway_periph_frac=float((air_ds & shell).sum() / max(air_ds.sum(), 1)),
             airway_periph_over_artery_periph=float((air_ds & shell).sum() / max((art_ds & shell).sum(), 1)))
    for i, name in LOBES.items():
        f[f"airway_lumen_ml_{name}"] = float(((m == 1) & (lobes == i)).sum() * ml)
    return f


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]; device = os.environ.get("DEVICE", "gpu")
    tasks = sys.argv[2].split(",") if len(sys.argv) > 2 and not sys.argv[2].isdigit() else list(TASKS)
    os.makedirs(f"{OUT}/seg_extra", exist_ok=True)
    cases = list(np.random.default_rng(0).permutation(list(pd.read_csv(f"{OUT}/{sys.argv[1]}").case)))
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/")); cases = [c for c in cases if zlib.crc32(c.encode()) % n == k]
    if os.environ.get("PRIORITY"):
        prio = set(pd.read_csv(f"{OUT}/{os.environ['PRIORITY']}").case); cases.sort(key=lambda c: c not in prio)
    ready = lambda c: os.path.exists(os.path.join(CACHE, f"{c}.npy")) and os.path.exists(f"{OUT}/lobes_crop/{c}.npz") and os.path.exists(f"{OUT}/lobe_feats/{c}.json")

    def complete(c):
        j = f"{OUT}/seg_extra/{c}.json"
        return os.path.exists(j) and all(KEY[t] in json.load(open(j)) for t in tasks)

    limit = int(sys.argv[-1]) if sys.argv[-1].isdigit() and len(sys.argv) > 2 else 0
    todo = [c for c in cases if not complete(c) and ready(c)]
    if limit:
        todo = todo[:limit]
    print(f"seg_extra {tasks} on {device}: {len(todo)} patients ready and to do (of {len(cases)} in the shard)", flush=True)
    t0 = time.time(); fails = 0
    for i, c in enumerate(todo, 1):
        try:
            t = time.time(); vol = np.load(os.path.join(CACHE, f"{c}.npy")); lobes = np.load(f"{OUT}/lobes_crop/{c}.npz")["lobes"]
            sp = tuple(json.load(open(f"{OUT}/lobe_feats/{c}.json"))["spacing"]); ml = float(np.prod(sp)) / 1000
            jp = f"{OUT}/seg_extra/{c}.json"; f = json.load(open(jp)) if os.path.exists(jp) else {}
            masks = dict(np.load(f"{OUT}/seg_extra/{c}.npz")) if os.path.exists(f"{OUT}/seg_extra/{c}.npz") else {}
            times = {}
            for tname in tasks:
                if KEY[tname] in f:
                    continue
                t1 = time.time(); m = run_task(TASKS[tname], vol, sp, device); masks[tname] = m; times[tname] = time.time() - t1
                f |= {"nodules": f_nodules, "effusion": f_effusion}.get(tname, lambda m, l, ml: f_vessels(m, l, ml, sp))(m, lobes, ml)
            np.savez_compressed(f"{OUT}/seg_extra/{c}.tmp.npz", **masks); os.replace(f"{OUT}/seg_extra/{c}.tmp.npz", f"{OUT}/seg_extra/{c}.npz")
            json.dump(f, open(f"{OUT}/seg_extra/{c}.tmp", "w")); os.replace(f"{OUT}/seg_extra/{c}.tmp", jp)
            print(f"[{i}/{len(todo)}] {c}: {', '.join(f'{k} {v:.0f}s' for k, v in times.items())} | total {time.time()-t:.0f}s | nodules {f.get('nod_n', float('nan')):.0f}, effusion {f.get('eff_pleural_ml', float('nan')):.0f} ml, airway lumen {f.get('airway_lumen_ml', float('nan')):.0f} ml | {(time.time()-t0)/60:.0f} min", flush=True)
            del vol, lobes, masks; gc.collect()
        except Exception as e:
            fails += 1; print(f"[{i}/{len(todo)}] {c}: FAILED {type(e).__name__}: {e}", flush=True)
    print(f"seg_extra finished: {fails} failed", flush=True); sys.exit(3 if fails else 0)
