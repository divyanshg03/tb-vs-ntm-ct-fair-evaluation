"""Extract acquisition / scanner / protocol fields from ONE DICOM header per patient (plus the first and last slice for the z extent).
Output: OUTPUT_DIR/acq_headers.csv, one row per archive case (1,301). No pixel data is read; CPU only, a few minutes.
These fields are the candidate 'shortcuts' (anything about HOW the scan was taken rather than WHAT is in it) that shortcut_check.py tests."""
import io, os, time, zipfile
import numpy as np, pandas as pd, pydicom
from dotenv import load_dotenv
from zip_load import case_index

FIELDS = ["Manufacturer", "ManufacturerModelName", "InstitutionName", "StationName", "SeriesDescription", "StudyDescription", "ProtocolName",
          "SoftwareVersions", "DeviceSerialNumber", "ConvolutionKernel", "FilterType", "PatientPosition", "ScanOptions", "AcquisitionType",
          "BodyPartExamined", "KVP", "XRayTubeCurrent", "ExposureTime", "Exposure", "CTDIvol", "SpiralPitchFactor", "SingleCollimationWidth",
          "TotalCollimationWidth", "RevolutionTime", "TableHeight", "ReconstructionDiameter", "DataCollectionDiameter", "SliceThickness",
          "Rows", "Columns", "RescaleIntercept", "RescaleSlope", "PixelPaddingValue", "WindowCenter", "WindowWidth", "PatientAge", "PatientSex",
          "StudyDate", "AcquisitionTime", "ContrastBolusAgent", "SeriesNumber", "AcquisitionNumber"]


def val(h, k):
    v = getattr(h, k, None)
    if v is None or v == "":
        return np.nan
    if isinstance(v, (list, pydicom.multival.MultiValue)):
        v = v[0] if len(v) else np.nan
    return v


def z_of(h):
    p = getattr(h, "ImagePositionPatient", None)
    return float(p[2]) if p is not None else float(getattr(h, "SliceLocation", np.nan))


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]; ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip")
    idx = case_index(ZIP); zf = zipfile.ZipFile(ZIP); rows = []; t0 = time.time()
    for n, (key, mem) in enumerate(sorted(idx.items()), 1):
        mem = sorted(mem)
        rd = lambda m: pydicom.dcmread(io.BytesIO(zf.read(m)), stop_before_pixels=True)
        h, h0, h1 = rd(mem[len(mem) // 2]), rd(mem[0]), rd(mem[-1])
        r = {"key": key, "case": key.replace("/", "_"), "n_slices": len(mem), "z_extent_mm": abs(z_of(h1) - z_of(h0)),
             "pix_mm": float(h.PixelSpacing[0]) if hasattr(h, "PixelSpacing") else np.nan}
        r |= {k: val(h, k) for k in FIELDS}
        rows.append(r)
        if n % 200 == 0:
            print(f"{n}/{len(idx)} ({time.time()-t0:.0f}s)", flush=True)
    d = pd.DataFrame(rows)
    d["case"] = d["case"].str.replace("NTM_Case_", "NTM_Case_", regex=False)
    sd = d.StudyDate.astype(str).str.replace(r"\.0$", "", regex=True)
    d["year"] = pd.to_numeric(sd.str[:4], errors="coerce"); d["month"] = pd.to_numeric(sd.str[4:6], errors="coerce")
    d["day_index"] = (pd.to_datetime(sd, format="%Y%m%d", errors="coerce") - pd.Timestamp("2014-01-01")).dt.days
    at = d.AcquisitionTime.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    d["hour"] = pd.to_numeric(at.str[:2], errors="coerce")
    d["dicom_age"] = pd.to_numeric(d.PatientAge.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    d["is_GE"] = d.ManufacturerModelName.eq("BrightSpeed")
    d.to_csv(f"{OUT}/acq_headers.csv", index=False)
    print("saved", f"{OUT}/acq_headers.csv", d.shape)
    print(d.groupby(["is_GE", d.key.str.split('/').str[0]]).size())
