"""Clean clinical table from PatientIndex.xlsx. Use this instead of reading the sheets directly.

Known problems in the raw sheets (checked 2026-11-21, see docs/DATA_NOTES.md):
  * NTM sheet has no rows for Case_226 / Case_227, and TWO conflicting rows each for Case_252 / Case_253 (different age and species).
    The right row for each scan cannot be recovered, so those four cases get no clinical data (all four are non-GE scanners).
  * TB sheet has 3 blank rows and a legend line ("Gender 1:Male 2:Female") typed into the ID column.
  * Blank symptom cells mean 'absent'; one column holds stray spaces.
"""
import os
import numpy as np
import pandas as pd

SYM = ["Chest pain", "Cough", "Expectoration", "Fever", "Chest tightness", "Haemoptysis", "Gasp", "Dyspnoea", "Chills", "Fatigue", "Night sweats", "Weight loss"]
AMBIGUOUS = {"NTM_Case_252", "NTM_Case_253"}      # two conflicting index rows each
NO_ROW = {"NTM_Case_226", "NTM_Case_227"}         # scan exists, no index row
ID_PATTERN = r"^(Case|TB)_\d+$"


def load_clinical(path=None):
    """One row per usable case: case ('NTM_Case_001' / 'TB_TB_001' style, matching the file names in output/), Age, male, 12 symptom flags, species."""
    path = path or os.environ["PATIENT_INDEX"]
    if str(path).lower().endswith(".csv"):                 # already cleaned (data/clinical_clean.csv of the Hugging Face dataset)
        return pd.read_csv(path)
    sheets = pd.read_excel(path, sheet_name=None)
    parts = []
    for cls in ("NTM", "TB"):
        v = sheets[cls].copy()
        v = v[v["Number"].astype(str).str.strip().str.match(ID_PATTERN, na=False)]   # drops blank rows and the legend line
        v["case"] = cls + "_" + v["Number"].astype(str).str.strip()
        v["species"] = v["Strain Type"] if "Strain Type" in v else np.nan
        parts.append(v)
    d = pd.concat(parts, ignore_index=True)
    d = d[~d.case.isin(AMBIGUOUS)]
    d[SYM] = d[SYM].apply(pd.to_numeric, errors="coerce").fillna(0)
    d["Age"] = pd.to_numeric(d["Age"], errors="coerce")
    d["male"] = (pd.to_numeric(d["Gender"], errors="coerce") == 1).astype(float)
    d = d[["case", "Age", "male"] + SYM + ["species"]]
    assert d.case.is_unique, "duplicate case ids survived cleaning"
    return d.reset_index(drop=True)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    c = load_clinical()
    print(len(c), "rows;", c.case.str.startswith("NTM").sum(), "NTM,", c.case.str.startswith("TB").sum(), "TB;", c.Age.isna().sum(), "missing ages")
