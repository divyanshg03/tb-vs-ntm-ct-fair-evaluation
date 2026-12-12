"""Lung mask from TotalSegmentator (nnU-Net based): union of the five lung lobes. Input: DICOM folder or NIfTI. Returns bool [z,y,x] aligned
with volume.load_case's ordering (slices sorted by ImagePositionPatient z, ascending)."""
import os, sys, time, tempfile
import numpy as np, nibabel as nib
from totalsegmentator.python_api import totalsegmentator
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


def _in_process(self, src, dst, save_probabilities=False, overwrite=True, folder_with_segs_from_prev_stage=None, **_ignored):
    """nnU-Net's default predict_from_files spawns worker processes; each re-imports torch+CUDA (~1.6 GB commit) and fails with WinError 1455
    on this memory-tight machine. Run everything in this process instead. Inference still runs on the GPU."""
    return self.predict_from_files_sequential(src, dst, save_probabilities, overwrite, folder_with_segs_from_prev_stage)


nnUNetPredictor.predict_from_files = _in_process

LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]


def lung_mask_total(src, fast=True):
    with tempfile.TemporaryDirectory() as out:
        totalsegmentator(src, out, task="total", fast=fast, roi_subset=LOBES, quiet=False, ml=False, nr_thr_resamp=1, nr_thr_saving=1, device="gpu")
        m = None
        for l in LOBES:
            a = nib.load(os.path.join(out, l + ".nii.gz"))
            d = np.asanyarray(a.dataobj) > 0
            m = d if m is None else (m | d)
        aff = a.affine
    # TotalSegmentator returns RAS-oriented [x,y,z] arrays: convert to [z,y,x] with z ascending (feet->head), rows top->bottom like DICOM
    return np.transpose(m, (2, 1, 0)), aff


if __name__ == "__main__":
    t = time.time(); m, aff = lung_mask_total(sys.argv[1], fast=(len(sys.argv) < 3 or sys.argv[2] != "full"))
    print("mask", m.shape, "voxels", m.sum(), f"{time.time()-t:.0f}s"); print(np.round(aff, 2))
