import os, time, sys
import numpy as np, torch
from dotenv import load_dotenv
from zip_load import case_index, load_case_zip
import seg_ts_fast   # applies the in-process nnU-Net patch
from totalsegmentator.python_api import totalsegmentator
import nibabel as nib
if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env")); torch.set_num_threads(12)
    ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip"); idx = case_index(ZIP)
    vol, sp = load_case_zip(ZIP, idx["NTM/Case_164"]); dz, dy, dx = sp
    mode = sys.argv[1]
    if mode == "half":   # pre-reduce in-plane resolution 2x (2x2 average) before TotalSegmentator, then keep that grid
        v = vol[:, :512, :512].astype(np.float32).reshape(vol.shape[0], 256, 2, 256, 2).mean((2, 4)).astype(np.int16); dy, dx = dy * 2, dx * 2
    else:
        v = vol
    img = nib.Nifti1Image(np.ascontiguousarray(v.transpose(2, 1, 0)), np.diag([-dx, -dy, dz, 1.0]))
    t = time.time()
    out = totalsegmentator(img, None, task="total", fast=True, roi_subset=seg_ts_fast.LOBES, ml=True, quiet=False, verbose=True, device="cpu", nr_thr_resamp=1, nr_thr_saving=1)
    print(f"TOTAL ({mode}, shape {v.shape}): {time.time()-t:.0f}s", flush=True)
