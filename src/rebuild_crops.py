r"""Rebuild the cached lung crops of patients that lobe_pass.py has ALREADY processed (lobe_pass.py skips finished patients, so it does not rebuild their crops).
No segmentation: the lung box saved in output/lobe_feats/<case>.json is cut out of the decoded scan again and written to BTP_CACHE/<case>.npy (int16 HU).
Needed before fm_colipri.py, fm_embed_cache.py, medpseg_extract.py or seg_extra.py on a machine without the crops (a new node, or after the cache was deleted).
Usage: python rebuild_crops.py <cohort csv in OUTPUT_DIR, column 'case'> [max_patients]   env SHARD="k/n" to run n processes side by side. Resumable."""
import json, os, sys, time, zlib
import numpy as np, pandas as pd
from dotenv import load_dotenv
from zip_load import case_index, load_case_zip
import paths                                                          # machine-specific locations (BTP_CACHE, AI_MODELS), see paths.py


def cut_crop(vol, meta, lobes_shape):
    """The saved lung box of a decoded scan; refuses a scan that does not match the one that was segmented."""
    z0, z1, y0, y1, x0, x1 = meta["bbox"]
    if list(vol.shape) != meta["full_shape"] or (z1 - z0, y1 - y0, x1 - x0) != tuple(lobes_shape):
        raise ValueError(f"scan {vol.shape} / box {meta['bbox']} do not match the saved segmentation {meta['full_shape']} / {tuple(lobes_shape)}")
    return np.ascontiguousarray(vol[z0:z1, y0:y1, x0:x1])


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]; ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip")
    CACHE = paths.require_cache(); os.makedirs(CACHE, exist_ok=True)
    k, n_shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    cases = [c for c in pd.read_csv(f"{OUT}/{sys.argv[1]}").case if zlib.crc32(c.encode()) % n_shards == k]
    done = [c for c in cases if os.path.exists(f"{OUT}/lobe_feats/{c}.json") and os.path.exists(f"{OUT}/lobes_crop/{c}.npz")]
    todo = [c for c in done if not os.path.exists(os.path.join(CACHE, f"{c}.npy"))]
    if len(sys.argv) > 2:
        todo = todo[: int(sys.argv[2])]
    print(f"shard {k}/{n_shards}: {len(todo)} crops to rebuild ({len(done)} of {len(cases)} patients are segmented; the others need lobe_pass.py)", flush=True)
    idx = case_index(ZIP); t0 = time.time(); failed = 0
    for n, c in enumerate(todo, 1):
        try:
            cls, case = c.split("_", 1)
            vol, _ = load_case_zip(ZIP, idx[f"{cls}/{case}"])
            crop = cut_crop(vol, json.load(open(f"{OUT}/lobe_feats/{c}.json")), np.load(f"{OUT}/lobes_crop/{c}.npz")["lobes"].shape)
            tmp = os.path.join(CACHE, f"{c}.tmp.npy")
            np.save(tmp, crop); os.replace(tmp, os.path.join(CACHE, f"{c}.npy"))
            print(f"[{n}/{len(todo)}] {c} {crop.shape} | {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception as e:                                        # report and carry on; a re-run retries only the missing ones
            failed += 1; print(f"[{n}/{len(todo)}] {c}: FAILED {type(e).__name__}: {e}", flush=True)
    print(f"done: {len(todo) - failed} rebuilt, {failed} failed", flush=True)
    sys.exit(3 if failed else 0)
