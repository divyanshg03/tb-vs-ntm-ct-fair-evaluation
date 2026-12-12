r"""Per-patient CPU pass. For every patient in the cohort list it completes whatever artefact is still missing:
  1. lobe labels + per-lobe features (TotalSegmentator 3 mm model on our own lung crop; labels in output/lobes_crop, features in output/lobe_feats/<case>.json,
     cropped CT cached on E:\BTP_Cache\lung_crops for later passes: foundation-model features, lesion nets). Safety net: < 1,500 ml lung found -> whole CT (seg_ts_fast).
  2. body-habitus proxies from the CT (body_features.py), stored in the same json.
  3. 'v2' tiles (output/patches_grid_ts2/<case>.npz, same format as patches_grid_ts): the 8x8 grid tiles cut with THIS pipeline's lung mask for EVERY patient, so that
     the tile pipeline cannot become a class shortcut (the first tiles of the NTM patients came from another segmentation run than the new TB tiles would).
Usage: python lobe_pass.py <cohort csv in OUTPUT_DIR, column 'case'> [max_patients]   env THREADS (default 8), SEG_THREADS (see seg_ts_fast), SHARD="k/n"
(process only the cases with crc32(case) % n == k, so n passes can run side by side: each pass is limited by single-threaded stages and uses ~4 GB RAM).
Resumable (a patient is complete when its json has the body features and its v2 tiles exist), atomic writes, random order (seed 0) so partial results stay balanced across
months and classes; the next patient is decoded in a background thread while the current one is segmented. Failures go to output/lobe_pass_failures.log and are skipped.
Exit code 3 if any patient failed in this run (the launcher then runs it again), else 0."""
import os, sys, time, json, gc, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from dotenv import load_dotenv
from zip_load import case_index, load_case_zip
from seg_ts_fast import lobe_labels_cropped
from lobe_features import lobe_features
from body_features import body_features
from patches_grid import extract_grid

import paths                                                          # machine-specific locations (BTP_CACHE, AI_MODELS), see paths.py
CACHE = paths.require_cache()


def jsonable(d):
    return {k: (None if (v is None or (isinstance(v, float) and not np.isfinite(v))) else float(v)) for k, v in d.items()}


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]; ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip")
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    TILES = f"{OUT}/patches_grid_ts2"
    for d in (CACHE, f"{OUT}/lobes_crop", f"{OUT}/lobe_feats", TILES):
        os.makedirs(d, exist_ok=True)
    cases = list(pd.read_csv(f"{OUT}/{sys.argv[1]}").case)
    cases = list(np.random.default_rng(0).permutation(cases))
    shard_k, shard_n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    cases = [c for c in cases if zlib.crc32(c.encode()) % shard_n == shard_k]            # stable split, independent of what is finished
    if os.environ.get("PRIORITY"):                                                        # env PRIORITY=<csv with 'case'>: those patients first (still in the seeded random order)
        prio = set(pd.read_csv(f"{OUT}/{os.environ['PRIORITY']}").case); cases.sort(key=lambda c: c not in prio)

    def complete(c):
        j = f"{OUT}/lobe_feats/{c}.json"
        return os.path.exists(j) and os.path.exists(f"{TILES}/{c}.npz") and "body_width_mm" in json.load(open(j))

    todo = [c for c in cases if not complete(c)]
    if len(sys.argv) > 2:
        todo = todo[: int(sys.argv[2])]
    print(f"shard {shard_k}/{shard_n}: {len(todo)} of {len(cases)} patients to do, {torch.get_num_threads()} threads", flush=True)
    n_failed = 0
    idx = case_index(ZIP); t0 = time.time()

    def load(c):
        cls, case = c.split("_", 1)
        return load_case_zip(ZIP, idx[f"{cls}/{case}"])

    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(load, todo[0]) if todo else None
        for n, c in enumerate(todo, 1):
            t = time.time()
            try:
                vol, sp = nxt.result(); td = time.time() - t
                if n < len(todo):
                    nxt = ex.submit(load, todo[n])               # decode the next patient while this one is segmented
                t1 = time.time(); jpath = f"{OUT}/lobe_feats/{c}.json"
                if os.path.exists(jpath):                         # segmentation done in an earlier run: reuse the labels
                    f = json.load(open(jpath)); bb = tuple(f["bbox"]); lob = np.load(f"{OUT}/lobes_crop/{c}.npz")["lobes"]; how = "labels reused"
                else:
                    lob, bb, crop = lobe_labels_cropped(vol, sp, device=os.environ.get("SEG_DEVICE", "cpu")); how = "segmented"
                    np.savez_compressed(f"{OUT}/lobes_crop/{c}.tmp.npz", lobes=lob); os.replace(f"{OUT}/lobes_crop/{c}.tmp.npz", f"{OUT}/lobes_crop/{c}.npz")
                    np.save(os.path.join(CACHE, f"{c}.tmp.npy"), crop); os.replace(os.path.join(CACHE, f"{c}.tmp.npy"), os.path.join(CACHE, f"{c}.npy"))
                    f = lobe_features(crop, lob, sp)
                    f |= {"bbox": list(map(int, bb)), "spacing": [float(x) for x in sp], "full_shape": list(map(int, vol.shape)), "lung_voxels": int((lob > 0).sum())}
                    del crop
                ts = time.time() - t1
                f |= body_features(vol, sp, bb)
                z0, z1, y0, y1, x0, x1 = bb
                mask = np.zeros(vol.shape, bool); mask[z0:z1, y0:y1, x0:x1] = lob > 0
                res = extract_grid(vol, mask)
                if res is None:
                    raise RuntimeError("no lung tiles found")
                tmp = f"{TILES}/{c}.tmp.npz"
                np.savez_compressed(tmp, spacing=np.array(sp, np.float32), **res); os.replace(tmp, f"{TILES}/{c}.npz")
                json.dump({k: (jsonable({k: v})[k] if not isinstance(v, list) else v) for k, v in f.items()}, open(f"{OUT}/lobe_feats/{c}.tmp", "w"))
                os.replace(f"{OUT}/lobe_feats/{c}.tmp", jpath)
                print(f"[{n}/{len(todo)}] {c}: {how}, wait {td:.0f}s seg {ts:.0f}s total {time.time()-t:.0f}s | {len(res['patches'])} tiles | RML share {f['RML_share_abn']:.2f} | {(time.time()-t0)/60:.0f} min", flush=True)
                del vol, lob, mask, res; gc.collect()
            except Exception as e:                                # keep going; the case stays in the to-do list for the next run
                n_failed += 1
                with open(f"{OUT}/lobe_pass_failures.log", "a") as fh:
                    fh.write(f"{c}: {type(e).__name__}: {e}\n")
                print(f"[{n}/{len(todo)}] {c}: FAILED {type(e).__name__}: {e}", flush=True)
                if n < len(todo) and (nxt is None or nxt.done() and nxt.exception()):
                    nxt = ex.submit(load, todo[n])
    print(f"shard {shard_k}/{shard_n} finished: {n_failed} failed", flush=True)
    sys.exit(3 if n_failed else 0)
