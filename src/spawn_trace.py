"""Diagnostic: which code starts the ~12 'spawn' worker processes that appear for every patient in lobe_pass.py (each re-imports torch: ~0.5 GB RAM and ~9 CPU-s)?
Runs the cropped lobe pipeline once on an already-cached crop (E:\\BTP_Cache\\lung_crops) and prints the call stack of every multiprocessing Process.start().
Usage: python spawn_trace.py <case>   (a case that lobe_pass.py has finished).
NOTE the __main__ guard: spawn workers re-import this file, and without the guard every worker would re-run the whole script (recursive spawning, RAM exhausted)."""
import os, sys, json, time, traceback, collections
import numpy as np, torch
import multiprocessing.process as mp_process
from dotenv import load_dotenv


def main():
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    OUT = os.environ["OUTPUT_DIR"]
    case = sys.argv[1]
    starts = collections.Counter(); first = {}
    orig = mp_process.BaseProcess.start

    def traced(self):
        key = (self._target.__module__ + "." + getattr(self._target, "__qualname__", str(self._target))) if self._target else type(self).__name__
        starts[key] += 1
        if key not in first:
            first[key] = "".join(traceback.format_stack(limit=9)[:-1])
        return orig(self)

    mp_process.BaseProcess.start = traced
    from seg_ts_fast import lobe_labels_cropped               # imported after the hook so TotalSegmentator's own imports are covered
    f = json.load(open(f"{OUT}/lobe_feats/{case}.json"))
    crop = np.load(os.path.join(__import__("paths").require_cache(), f"{case}.npy")); sp = tuple(f["spacing"])
    print(f"{case}: cached crop {crop.shape}, spacing {sp}, torch threads {torch.get_num_threads()}", flush=True)
    t = time.time(); lab, bb, _ = lobe_labels_cropped(crop, sp, device="cpu"); dt = time.time() - t
    old = np.load(f"{OUT}/lobes_crop/{case}.npz")["lobes"]
    print(f"\nsegmentation {dt:.0f}s; result shape {lab.shape} vs stored {old.shape}", flush=True)
    if lab.shape == old.shape:
        print("  voxels that differ from the pass's stored labels:", int((lab != old).sum()), "of", int((old > 0).sum()), "lung voxels", flush=True)
    print("\nprocesses started via multiprocessing:", dict(starts))
    for k, s in first.items():
        print(f"\n--- first start of {k}:\n{s}")


if __name__ == "__main__":
    main()
