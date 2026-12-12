r"""TotalSegmentator (nnU-Net, GPU) lung mask from an already-decoded volume. The volume is handed over as an in-memory NIfTI built from
volume.load_case's [z,y,x] array (DICOM LPS axes -> RAS affine by flipping x,y), so there is no DICOM->NIfTI conversion and the mask comes
back in exactly the input grid: no orientation guessing. Weights: TOTALSEG_HOME_DIR = E:\AI_Models\TotalSegmentator."""
import os
import paths; paths.set_model_homes()                    # TOTALSEG_HOME_DIR from AI_MODELS unless set already
import numpy as np, nibabel as nib
from totalsegmentator.python_api import totalsegmentator
import importlib                                   # TotalSegmentator patches nnU-Net when its nnunet module is first imported (otherwise: on its first call, which would
importlib.import_module("totalsegmentator.nnunet")  # silently overwrite our patch below). Import it NOW so that our patch is installed after it and stays.
                                                   # (importlib, because "import totalsegmentator.nnunet" would rebind the name totalsegmentator = the package)
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
import nnunetv2.inference.predict_from_raw_data as _prd
from nnunetv2.utilities.utils import get_identifiers_from_splitted_dataset_folder, create_paths_fn
from batchgenerators.utilities.file_and_folder_operations import subfiles

LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]


# nnU-Net starts, for EVERY call, a 12-process pool (only to list one file name), a manager process, a preprocessing process and an export pool. On Windows
# these are 'spawn' processes that each re-import this program (torch, TotalSegmentator: ~0.5 GB RAM and ~9 CPU-s each), so ~15 processes x 0.5 GB were
# started per patient and a large part of the 55-65 s per patient was spent waiting for them (and, once, a worker crash hung the whole pass).
# Everything below runs in this one process instead; the computation itself is unchanged (checked: identical labels).
def _lists_no_pool(folder, file_ending, identifiers=None, num_processes=12):
    if identifiers is None:
        identifiers = get_identifiers_from_splitted_dataset_folder(folder, file_ending)
    files = subfiles(folder, suffix=file_ending, join=False, sort=True)
    return [create_paths_fn(folder, files, file_ending, f) for f in identifiers]


def _in_process(self, src, dst, save_probabilities=False, overwrite=True, folder_with_segs_from_prev_stage=None, use_cropped_logits_resampling=False, **_):
    return self.predict_from_files_sequential(src, dst, save_probabilities, overwrite, folder_with_segs_from_prev_stage,
                                              use_cropped_logits_resampling=use_cropped_logits_resampling)


_prd.create_lists_from_splitted_dataset_folder = _lists_no_pool
nnUNetPredictor.predict_from_files = _in_process

if os.environ.get("SEG_THREADS"):       # TotalSegmentator runs CPU inference with torch threads = multiprocessing.cpu_count() (24 here); this overrides that count
    import multiprocessing
    multiprocessing.cpu_count = lambda n=int(os.environ["SEG_THREADS"]): n


def lung_mask_ts(vol, spacing):
    """vol: int16 [z,y,x] HU, spacing (dz,dy,dx). Returns bool [z,y,x] lung mask (union of the 5 lobes)."""
    dz, dy, dx = spacing
    img = nib.Nifti1Image(np.ascontiguousarray(vol.transpose(2, 1, 0)), np.diag([-dx, -dy, dz, 1.0]))
    out = totalsegmentator(img, None, task="total", fast=True, roi_subset=LOBES, ml=True, quiet=True,
                           device="gpu", nr_thr_resamp=1, nr_thr_saving=1)
    lab = np.asanyarray(out.dataobj)
    return np.isin(lab, [10, 11, 12, 13, 14]).transpose(2, 1, 0)  # task "total" label ids of the 5 lobes


LOBE_IDS = {10: 1, 11: 2, 12: 3, 13: 4, 14: 5}          # TotalSegmentator 'total' ids -> 1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL


def lobe_labels_ts(vol, spacing, fastest=False, device="gpu"):
    """Like lung_mask_ts but keeps lobe identity: uint8 [z,y,x], 0 = outside lung, 1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL.
    fastest=True uses TotalSegmentator's 6 mm model (about 10x less compute than the 3 mm default); device 'cpu' or 'gpu'."""
    dz, dy, dx = spacing
    img = nib.Nifti1Image(np.ascontiguousarray(vol.transpose(2, 1, 0)), np.diag([-dx, -dy, dz, 1.0]))
    out = totalsegmentator(img, None, task="total", fast=not fastest, fastest=fastest, roi_subset=LOBES, ml=True, quiet=True,
                           device=device, nr_thr_resamp=1, nr_thr_saving=1)
    lab = np.asanyarray(out.dataobj)
    lut = np.zeros(256, np.uint8)
    for k, v in LOBE_IDS.items():
        lut[k] = v
    return lut[lab.astype(np.uint8)].transpose(2, 1, 0)


def _down(vol, spacing, f_xy=2, f_z=2):
    """Average-pool the CT by f_xy in plane and f_z along z (the 3 mm network does not need finer input); returns int16 volume and new spacing."""
    z, y, x = vol.shape
    zc, yc, xc = z - z % f_z, y - y % f_xy, x - x % f_xy
    v = vol[:zc, :yc, :xc].astype(np.float32).reshape(zc // f_z, f_z, yc // f_xy, f_xy, xc // f_xy, f_xy).mean((1, 3, 5))
    return v.astype(np.int16), (spacing[0] * f_z, spacing[1] * f_xy, spacing[2] * f_xy)


def _up(lab, shape, f_xy=2, f_z=2):
    """Nearest-neighbour upsample of a label map back to the original voxel grid (edge slices repeat the last label)."""
    out = np.repeat(np.repeat(np.repeat(lab, f_z, 0), f_xy, 1), f_xy, 2)
    pad = [(0, max(s - o, 0)) for s, o in zip(shape, out.shape)]
    out = np.pad(out, pad, mode="edge")
    return out[: shape[0], : shape[1], : shape[2]]


def lobe_labels_ts_lowres(vol, spacing, device="cpu"):
    """Lobe labels via TotalSegmentator's 3 mm model, run on a 2x down-sampled CT (about 4x less time and memory on the CPU), returned on the ORIGINAL grid."""
    v, sp = _down(vol, spacing)
    lab = lobe_labels_ts(v, sp, fastest=False, device=device)
    return _up(lab, vol.shape)


def lung_bbox(vol, spacing, margin_mm=20.0):
    """Cheap lung bounding box (z0,z1,y0,y1,x0,x1) from an air threshold on a 4x down-sampled copy: air (< -320 HU) not touching the volume border,
    components larger than 10 % of the largest. About 1-2 s on the CPU; used only to crop the CT before TotalSegmentator (not as a lung mask)."""
    from scipy import ndimage as ndi
    f = 4
    z, y, x = vol.shape
    small = vol[: z - z % 2, : y - y % f, : x - x % f].astype(np.float32).reshape((z - z % 2) // 2, 2, (y - y % f) // f, f, (x - x % f) // f, f).mean((1, 3, 5))
    air = small < -320
    lab, n = ndi.label(air)
    if n == 0:
        return 0, z, 0, y, 0, x
    border = np.unique(np.concatenate([lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    sizes = np.bincount(lab.ravel(), minlength=n + 1); sizes[0] = 0; sizes[border[border > 0]] = 0
    if sizes.max() == 0:
        return 0, z, 0, y, 0, x
    keep = np.isin(lab, np.flatnonzero(sizes > 0.1 * sizes.max()))
    zz, yy, xx = np.nonzero(keep)
    dz, dy, dx = spacing
    mz, my, mx = int(margin_mm / (2 * dz)), int(margin_mm / (f * dy)), int(margin_mm / (f * dx))
    z0, z1 = max((zz.min() - mz) * 2, 0), min((zz.max() + mz + 1) * 2, z)
    y0, y1 = max((yy.min() - my) * f, 0), min((yy.max() + my + 1) * f, y)
    x0, x1 = max((xx.min() - mx) * f, 0), min((xx.max() + mx + 1) * f, x)
    return int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)


def lobe_labels_cropped(vol, spacing, device="cpu", min_lung_ml=1500.0):
    """Lobe labels with the rough-crop pass replaced by our own lung crop (the rough pass is ~40 % of the CPU time).
    Returns (labels uint8 in the CROP frame, bbox, cropped int16 volume).
    Safety net (class-blind, anatomical): if the cropped run finds less than min_lung_ml of lung (an adult has 2-8 L), the crop missed the lungs (seen in 2 of
    279 patients, whose lung air is connected to the outside air so that the air component touched the border and was dropped); the CT is then segmented whole."""
    dz, dy, dx = spacing
    full = (0, vol.shape[0], 0, vol.shape[1], 0, vol.shape[2])
    bb = lung_bbox(vol, spacing)
    for attempt in range(2):
        z0, z1, y0, y1, x0, x1 = bb
        crop = np.ascontiguousarray(vol[z0:z1, y0:y1, x0:x1])
        img = nib.Nifti1Image(np.ascontiguousarray(crop.transpose(2, 1, 0)), np.diag([-dx, -dy, dz, 1.0]))
        out = totalsegmentator(img, None, task="total", fast=True, roi_subset=None, ml=True, quiet=True, device=device, nr_thr_resamp=1, nr_thr_saving=1)
        lab = np.asanyarray(out.dataobj)
        lut = np.zeros(256, np.uint8)
        for k, v in LOBE_IDS.items():
            lut[k] = v
        lobes = lut[lab.astype(np.uint8)].transpose(2, 1, 0)
        lung_ml = float((lobes > 0).sum()) * dz * dy * dx / 1000.0
        if lung_ml >= min_lung_ml or bb == full:
            return lobes, bb, crop
        print(f"   lung found in the crop only {lung_ml:.0f} ml (< {min_lung_ml:.0f}): segmenting the whole CT instead", flush=True)
        bb = full
