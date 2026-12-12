"""Original fold-local class-weight fitting and trial execution."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import joint_tuning as j
from joint_tuning import json_text, timestamp
from benchmark_baseline import digest

def fit_worker(job, plan_path=None):
    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight

    plan = j.read_json(plan_path)
    params = dict(plan["params"], C=job.get("C", plan["params"]["C"]))
    parent = j.read_json(j.SPEC)
    j.runtime(parent)
    values, groups = j.data(outer=False)
    [(X, y)] = values
    pools = j.verify_pools(parent)
    rows = []
    rule = job["weight_rule"]
    categories = np.arange(j.CLASS_COUNT)
    for k, ((train, valid), fixed) in enumerate(zip(j.partitions(y, plan["seed"]), parent["folds"]), 1):
        if (digest(train), digest(valid)) != (fixed["train_sha256"], fixed["val_sha256"]):
            raise ValueError("The fold differs from the frozen exact SVC evaluation")
        count = np.bincount(y[train], minlength=j.CLASS_COUNT)
        if rule is None:
            configured = None
            weights = np.ones(j.CLASS_COUNT)
        elif rule == "balanced":
            configured = rule
            weights = compute_class_weight(configured, classes=categories, y=y[train])
        else:
            weights = count.astype(np.float64) ** (-rule)
            weights /= np.dot(count, weights) / len(train)
            configured = {int(c): float(w) for c, w in zip(categories, weights)}
        mean = float(np.dot(count, weights) / len(train))
        if not np.isclose(mean, 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("The average training-sample class weight is not one")
        row = j.fit_one("RBF-SVC", dict(params, class_weight=configured), plan["seed"],
                        (X[train], y[train]), (X[valid], y[valid]), groups)
        rows.append(dict(row, fold=k, train_support=count.tolist(), class_weights=weights.tolist(), sample_weight_mean=mean))
    cm = np.sum([row["confusion"] for row in rows], axis=0)
    print(json_text(dict(j.summary(cm, groups), confusion=cm.tolist(), folds=rows,
                         fit_s=sum(row["fit_s"] for row in rows), predict_s=sum(row["predict_s"] for row in rows),
                         cpu_affinity=j.cpu_ids(), thread_pools=pools)), flush=True)

def execute_trial(row, timeout, path, worker_path=None):
    row["started_at"] = timestamp()
    print("START", row["started_at"], row["id"], row["weight_rule"], flush=True)
    start = time.perf_counter()
    try:
        proc = subprocess.run([sys.executable, "-u", str(worker_path or Path(__file__).resolve()), "--worker", json_text(row)],
                              capture_output=True, encoding="utf-8", timeout=timeout)
        if proc.returncode:
            row.update(status="failed", error=proc.stderr.strip() or proc.stdout.strip())
        else:
            row.update(json.loads(proc.stdout), status="ok", stderr=proc.stderr)
    except subprocess.TimeoutExpired:
        row.update(status="timeout", error=f"Worker exceeded {timeout} seconds")
    except (ValueError, OSError) as error:
        row.update(status="failed", error=str(error))
    row.update(worker_wall_s=time.perf_counter() - start, finished_at=timestamp())
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json_text(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print("DONE", row["finished_at"], row["id"], row["status"], row.get("macro_f1"), row.get("accuracy"),
          row.get("tail_correct"), row.get("error", "")[-500:], flush=True)
    return row
