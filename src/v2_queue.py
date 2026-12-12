r"""Unattended GPU queue for plan v2 (docs/PLAN_V2.md). Every step is resumable, so the queue can be restarted at any time. Log: output/v2_queue.log, step logs in output/.
  1  wait for the pilot (month-weighted image model on the 279 v1-dev patients) and score it with every pooling rule (pool_eval.py ... pilot)
  2  benchmark the TotalSegmentator lesion-mark tasks (nodules, effusion, vessels) on 3 cached lung crops and keep only the tasks that fit the time budget
  3  run those tasks on the development patients whose crops are ready, in batches, until all development tiles exist
  4  component C: tile CNN, month-matched weights, five folds on the 671 dev patients (train_v2.py cv)
  5  component H2b: attention-MIL CNN, same folds (MODE=mil)
  6  the lesion-mark tasks on all remaining patients (dev first, then test) until the CPU pass is finished
Never touches the test patients' labels or any test2 step. Usage: python v2_queue.py"""
import os, re, sys, time, subprocess, json
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable                      # paths follow the location of this file
OUT = os.environ.get("OUTPUT_DIR") or os.path.join(os.path.dirname(SRC), "output")
LOG = os.path.join(OUT, "v2_queue.log")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg + "\n")


def run(args, logfile, env=None, tries=4):
    e = dict(os.environ); e.update(env or {})
    for t in range(tries):
        with open(logfile, "ab") as fh:
            fh.write(f"\n{time.strftime('%Y-%m-%dT%H:%M:%S')} start {' '.join(args)} (try {t + 1})\n".encode())
            rc = subprocess.call([PY, "-u", "-W", "ignore", *args], cwd=SRC, stdout=fh, stderr=subprocess.STDOUT, env=e)
        if rc in (0, 3):
            return rc
        log(f"{' '.join(args)} exited with code {rc}; retrying")
        time.sleep(20)
    return rc


def dev2_cases():
    return list(pd.read_csv(f"{OUT}/cohort_dev2.csv").case)


def dev2_tiles_done():
    return all(os.path.exists(f"{OUT}/patches_grid_ts2/{c}.npz") for c in dev2_cases())


def folds_done(tag):
    return all(os.path.exists(f"{OUT}/v2_img/{tag}/oof_fold{k}.npz") for k in range(5))


def tail_text(path, n=60000):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2); size = fh.tell(); fh.seek(max(size - n, 0)); return fh.read().decode("utf-8", errors="ignore").replace("\x00", "")
    except FileNotFoundError:
        return ""


if __name__ == "__main__":
    log("queue started")
    # 1 ------------------------------------------------------------------------------------------------------------------------------------------------
    PILOT = "resnet18_month_s0_p0_pilotv1"
    while not folds_done(PILOT):
        time.sleep(60)
    if not os.path.exists(f"{OUT}/pilot_pool_done.txt"):
        run(["pool_eval.py", PILOT, "pilotC", "pilot"], f"{OUT}/pool_eval_pilot.log"); open(f"{OUT}/pilot_pool_done.txt", "w").write("done")
        log("pilot scored (output/pool_eval_pilot.log)")
    # 2 ------------------------------------------------------------------------------------------------------------------------------------------------
    BENCH = f"{OUT}/seg_extra_bench.log"; tasks = None
    if not os.path.exists(f"{OUT}/seg_extra_tasks.txt"):
        for f in os.listdir(f"{OUT}/seg_extra") if os.path.isdir(f"{OUT}/seg_extra") else []:
            pass
        run(["seg_extra.py", "cohort_dev2.csv", "nodules,effusion,vessels", "3"], BENCH, tries=2)
        txt = tail_text(BENCH); per = {"nodules": [], "effusion": [], "vessels": []}
        for m in re.finditer(r"\[\d+/\d+\] [^:]+: ((?:\w+ \d+s(?:, )?)+) \|", txt):
            for k, v in re.findall(r"(\w+) (\d+)s", m.group(1)):
                per[k].append(float(v))
        med = {k: (sorted(v)[len(v) // 2] if v else None) for k, v in per.items()}
        log(f"seg_extra benchmark median seconds per patient: {med}")
        if all(v is not None for v in med.values()) and sum(med.values()) <= 90:
            tasks = "nodules,effusion,vessels"
        elif med["nodules"] is not None and med["effusion"] is not None and med["nodules"] + med["effusion"] <= 60:
            tasks = "nodules,effusion"
        else:
            tasks = "none"
        open(f"{OUT}/seg_extra_tasks.txt", "w").write(tasks)
    tasks = open(f"{OUT}/seg_extra_tasks.txt").read().strip(); log(f"lesion-mark tasks chosen: {tasks}")
    # 3 ------------------------------------------------------------------------------------------------------------------------------------------------
    if tasks != "none":
        while not dev2_tiles_done():
            rc = run(["seg_extra.py", "cohort_dev2.csv", tasks, "25"], f"{OUT}/seg_extra_dev2.log", tries=2)
            txt = tail_text(f"{OUT}/seg_extra_dev2.log", 4000)
            if re.search(r"seg_extra .* on gpu: 0 patients ready", txt.split("start ")[-1]):
                time.sleep(180)                                    # nothing ready yet: wait for the CPU pass
    while not dev2_tiles_done():
        time.sleep(120)
    log("all development tiles exist")
    # 4 ------------------------------------------------------------------------------------------------------------------------------------------------
    TAG_C = "resnet18_month_s0_p0"
    if not folds_done(TAG_C):
        run(["train_v2.py", "cv"], f"{OUT}/train_v2_C.log", env=dict(ARCH="resnet18", WEIGHTS="month", SEED="0", PART="0", MODE="tile"), tries=6)
    log("component C cv finished")
    # 5 ------------------------------------------------------------------------------------------------------------------------------------------------
    TAG_M = "resnet18_month_s0_p0_mil"
    if not folds_done(TAG_M):
        run(["train_v2.py", "cv"], f"{OUT}/train_v2_MIL.log", env=dict(ARCH="resnet18", WEIGHTS="month", SEED="0", PART="0", MODE="mil"), tries=6)
    log("component H2b (attention-MIL) cv finished")
    # 5b: side experiments, one at a time (the 16 GB machine cannot run them next to the CNN and two CPU shards)
    run(["fm_colipri.py", "cohort_ge1078.csv"], f"{OUT}/fm_colipri_run.log", tries=3); log("COLIPRI embeddings of the ready patients finished (component E2)")
    run(["medpseg_extract.py", "cohort_medpseg_pilot.csv", "120", "10"], f"{OUT}/medpseg_pilot_run.log", tries=3); log("MEDPSeg pilot on 120 patients finished (component H3)")
    # 6 ------------------------------------------------------------------------------------------------------------------------------------------------
    if tasks != "none":
        while True:
            rc = run(["seg_extra.py", "cohort_ge1078.csv", tasks, "40"], f"{OUT}/seg_extra_rest.log", env=dict(PRIORITY="cohort_dev2.csv"), tries=2)
            txt = tail_text(f"{OUT}/seg_extra_rest.log", 4000).split("start ")[-1]
            if re.search(r"seg_extra .* on gpu: 0 patients ready", txt):
                if os.path.exists(f"{OUT}/pass_ge1078_done.txt"):
                    break
                time.sleep(180)
    # 7 ------------------------------------------------------------------------------------------------------------------------------------------------
    run(["fm_colipri.py", "cohort_ge1078.csv"], f"{OUT}/fm_colipri_run.log", tries=3); log("COLIPRI embeddings of all patients finished")
    run(["fm_embed_cache.py", "ctfm"], f"{OUT}/fm_ctfm_cache.log", tries=3); log("CT-FM embeddings finished")
    run(["fm_embed_cache.py", "merlin"], f"{OUT}/fm_merlin_cache.log", tries=3); log("Merlin embeddings finished")
    open(f"{OUT}/v2_queue_done.txt", "w").write("done"); log("queue finished")
