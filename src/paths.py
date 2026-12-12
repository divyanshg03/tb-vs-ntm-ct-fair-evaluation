r"""Machine-specific locations, in ONE place. The project was developed on a Windows laptop (data on D:, weights and caches on E:); on another machine set
environment variables instead of editing code:
  BTP_CACHE   folder for the cached lung crops <case>.npy (about 60 GB for 1,078 patients; written by lobe_pass.py, rebuilt by rebuild_crops.py)     laptop default: E:\BTP_Cache\lung_crops
  AI_MODELS   folder for downloaded model weights; HF_HOME and TOTALSEG_HOME_DIR are derived from it unless set already   laptop default: E:\AI_Models
On a non-Windows machine without these variables the code stops with a clear message instead of silently writing into the current folder."""
import os

_WIN = os.name == "nt"
CACHE = os.environ.get("BTP_CACHE") or (r"E:\BTP_Cache\lung_crops" if _WIN else None)
AI_MODELS = os.environ.get("AI_MODELS") or (r"E:\AI_Models" if _WIN else None)


def require_cache():
    if not CACHE:
        raise SystemExit("Set the environment variable BTP_CACHE to the folder for the cached lung crops (see docs/HANDOVER.md).")
    return CACHE


def set_model_homes():
    """Point Hugging Face and TotalSegmentator at AI_MODELS (does not override variables that are already set)."""
    if AI_MODELS:
        os.environ.setdefault("HF_HOME", os.path.join(AI_MODELS, "HuggingFace"))
        os.environ.setdefault("TOTALSEG_HOME_DIR", os.path.join(AI_MODELS, "TotalSegmentator"))
