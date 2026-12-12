"""Read access to the frozen split. Everything except the final evaluation must use dev() only."""
import os
import pandas as pd

_PATH = os.path.join(os.path.dirname(__file__), "..", "splits", "ge486_split.csv")


def _all():
    return pd.read_csv(_PATH)


def dev():
    """Development patients (months with both classes, before 2018-09). Columns: case, y, month, role, fold_s0..fold_s4."""
    d = _all(); return d[d.role == "dev"].reset_index(drop=True)


def extra_train():
    d = _all(); return d[d.role == "extra_train"].reset_index(drop=True)


def locked_test():
    """The locked temporal hold-out. Only the final, pre-registered evaluation may call this (set ALLOW_LOCKED_TEST=1 for that one run)."""
    if os.environ.get("ALLOW_LOCKED_TEST") != "1":
        raise PermissionError("locked_test() is reserved for the single final evaluation; see splits/README.txt")
    d = _all(); return d[d.role == "locked_test"].reset_index(drop=True)


def folds(seed=0):
    """Fold id (0-4) for every dev patient, partition number `seed` (0-4)."""
    d = dev(); return d.set_index("case")[f"fold_s{seed}"]


# ---- split v2 (all 1,078 GE patients; see make_splits_v2.py and docs/PLAN_V2.md) ----
_PATH2 = os.path.join(os.path.dirname(__file__), "..", "splits", "ge1078_split.csv")


def v2():
    return pd.read_csv(_PATH2)


def dev2():
    """Development patients of split v2 (scanned before 2018-09, in months that contain both classes). Columns incl. fold_s0..fold_s4."""
    d = v2(); return d[d.role2 == "dev"].reset_index(drop=True)


def test2():
    """The v2 temporal test (2018-09 or later). It contains the 127 patients already evaluated once with the v1 models: a SECOND LOOK. Reserved for the final
    evaluation; needs ALLOW_TEST2=1."""
    if os.environ.get("ALLOW_TEST2") != "1":
        raise PermissionError("test2() is reserved for the final evaluation of plan v2 (docs/PLAN_V2.md); set ALLOW_TEST2=1 for that one run")
    d = v2(); return d[d.role2 == "test"].reset_index(drop=True)


def folds2(seed=0):
    d = dev2(); return d.set_index("case")[f"fold_s{seed}"]
