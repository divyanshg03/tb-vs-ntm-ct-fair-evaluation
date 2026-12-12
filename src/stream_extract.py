"""Extract patches for every case in archive.zip (read in place, never unpacked) into OUTPUT_DIR/patches/<class>_<case>.npz.
Cases are ordered NTM,TB,NTM,TB,... so the data is class-balanced whenever you stop. Resumable."""
import os, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
from zip_load import case_index, load_case_zip
from volume import segment_lungs
from patches import extract
from patches_lesion import extract_lesion
from patches_grid import extract_grid

ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip")
MODE = os.environ.get("PATCH_MODE", "random")  # random | lesion | grid (8x8 tiling); same cases, separate folders
LESION = MODE != "random"
OUT = os.path.join(os.environ["OUTPUT_DIR"], {"random": "patches", "lesion": "patches_lesion", "grid": "patches_grid"}[MODE])
EXTRACT = {"random": extract, "lesion": extract_lesion, "grid": extract_grid}[MODE]


def work(job):
    key, members = job
    cls, case = key.split("/")
    dst = os.path.join(OUT, f"{cls}_{case}.npz")
    if os.path.exists(dst):
        return key, "skip"
    try:
        vol, sp = load_case_zip(ZIP, members)
        if MODE == "grid":  # lung mask only decides which tiles hold lung: segment a half-resolution copy (4x less RAM/time), then enlarge
            small = segment_lungs(np.ascontiguousarray(vol[:, ::2, ::2]), close_px=11)
            mask = small.repeat(2, 1).repeat(2, 2)
            mask = np.pad(mask, ((0, 0), (0, vol.shape[1] - mask.shape[1]), (0, vol.shape[2] - mask.shape[2])))
        else:
            mask = segment_lungs(vol)
        res = EXTRACT(vol, mask, seed=zlib.crc32(case.encode()))
    except Exception as e:  # keep going; failed cases are listed in the log
        return key, f"FAILED {type(e).__name__}: {e}"
    if res is None:
        return key, "NO PATCHES"
    np.savez_compressed(dst, spacing=np.array(sp, np.float32), **res)
    return key, f"{len(res['patches'])} patches" if MODE == "grid" else f"{res['patches'].shape[0]} slices"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    idx = case_index(ZIP)
    ntm = sorted(k for k in idx if k.startswith("NTM/"))
    tb = sorted(k for k in idx if k.startswith("TB/"))
    order = [k for pair in zip(ntm, tb) for k in pair] + tb[len(ntm):]
    if LESION:  # only the cases already used for the random-patch experiments, so results are comparable
        have = {f[:-4] for f in os.listdir(os.path.join(os.environ["OUTPUT_DIR"], "patches"))}
        order = [k for k in order if k.replace("/", "_") in have]
    jobs = [(k, idx[k]) for k in order if not os.path.exists(os.path.join(OUT, k.replace("/", "_") + ".npz"))]
    print(f"{len(jobs)} cases to do ({len(ntm)} NTM, {len(tb)} TB in archive)", flush=True)
    t = time.time()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 3))) as ex:
        for i, (k, r) in enumerate(ex.map(work, jobs), 1):
            print(f"[{i}/{len(jobs)}] {k}: {r}  ({time.time()-t:.0f}s)", flush=True)
