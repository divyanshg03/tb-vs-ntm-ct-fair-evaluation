"""Extract patches for every case in DATA_ROOT (NTM/, TB/) into OUTPUT_DIR/patches/<class>_<case>.npz"""
import os, sys, time, glob, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
from volume import load_case, segment_lungs
from patches import extract

ROOT, OUT = os.environ["DATA_ROOT"], os.path.join(os.environ["OUTPUT_DIR"], "patches")


def work(path):
    cls, case = path.replace("\\", "/").split("/")[-2:]
    dst = os.path.join(OUT, f"{cls}_{case}.npz")
    if os.path.exists(dst):
        return cls, case, "skip"
    vol, sp = load_case(path)
    res = extract(vol, segment_lungs(vol), seed=zlib.crc32(case.encode()))
    if res is None:
        return cls, case, "NO PATCHES"
    np.savez_compressed(dst, spacing=np.array(sp, np.float32), **res)
    return cls, case, f"{res['patches'].shape[0]} slices x {res['patches'].shape[1]} patches"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cases = sorted(glob.glob(f"{ROOT}/NTM/Case_*") + glob.glob(f"{ROOT}/TB/*"))
    cases = [c for c in cases if os.path.isdir(c)]
    if len(sys.argv) > 1:
        cases = cases[:int(sys.argv[1])] if sys.argv[1].isdigit() else [c for c in cases if sys.argv[1] in c]
    t = time.time()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        for i, r in enumerate(ex.map(work, cases), 1):
            print(f"[{i}/{len(cases)}] {r[0]}/{r[1]}: {r[2]}  ({time.time()-t:.0f}s)", flush=True)
