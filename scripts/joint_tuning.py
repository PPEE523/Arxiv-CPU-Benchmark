"""Shared frozen protocol, runtime checks and metrics extracted from the experiment code."""
import csv
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from cpu_runtime import cpu_ids, restrict_cpu_ids, thread_pools

SPEC = Path("configs/joint_tuning.json")
PROTOCOL = Path("configs/evaluation_protocol.json")
GROUPS_FILE = Path("results/class_groups.csv")
SCALED = ("RBF-SVC", "LDA", "MLP")
CLASS_COUNT = 40
GL = 12
TZ = timezone(timedelta(hours=8))
SCORES = ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "head_recall", "medium_recall",
          "tail_recall", "tail_recall_excl_gl", "tail_micro_recall", "tail_correct", "tail_support",
          "predicted_class_count", "zero_recall_class_count")
COSTS = ("prep_s", "fit_s", "predict_s", "compute_total_s", "fit_cpu_s", "fit_avg_cpu_cores", "worker_wall_s")

def timestamp():
    return datetime.now(TZ).isoformat(timespec="milliseconds")

def json_text(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, obj):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)

def make_replacement(family, params, seed):
    from sklearn.svm import SVC
    if family != "RBF-SVC":
        raise ValueError("Only selected RBF-SVC tuning is included")
    return SVC(**params, random_state=seed)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def csv_rows(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

def data(outer):
    import numpy as np
    import pandas as pd
    from benchmark_baseline import digest
    from phase_02_protocol import raw

    protocol = read_json(PROTOCOL)
    names = ("train_28k", "valid_7k") if outer else ("train_28k",)
    with np.load(protocol["local_index_archive"], allow_pickle=False) as archive:
        ids = [archive[name] for name in names]
    for name, index, size in zip(names, ids, (28000, 7000)):
        if index.size != size or digest(index) != protocol["sha256"][name]:
            raise ValueError(f"Frozen index mismatch: {name}")
    if outer and np.intersect1d(*ids).size:
        raise ValueError("Train and validation indices overlap")
    labels = raw("node-label").ravel().astype(np.int64)
    features = raw("node-feat")
    values = [(features[index].astype(np.float32), labels[index]) for index in ids]
    table = pd.read_csv(GROUPS_FILE)
    groups = table[table.protocol == "random_50k"].set_index("class_id").loc[range(CLASS_COUNT), "group"].to_numpy()
    return values, groups

def partitions(y, seed):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(y, y))
    if not np.array_equal(np.sort(np.concatenate([val for _, val in folds])), np.arange(y.size)):
        raise ValueError("Inner validation indices do not partition the 28K training rows")
    for train, val in folds:
        if np.intersect1d(train, val).size or len(set(y[train])) != CLASS_COUNT or len(set(y[val])) != CLASS_COUNT:
            raise ValueError("Inner fold overlap or incomplete label coverage")
    return folds

def verify_hashes(paths):
    for path, expected in paths.items():
        if digest_file(path) != expected:
            raise ValueError(f"Protected file changed: {path}")

def summary(cm, groups):
    import numpy as np

    support, predicted, hits = cm.sum(axis=1), cm.sum(axis=0), cm.diagonal()
    if not support.all():
        raise ValueError("Scored partition must cover all classes")
    recall = hits / support
    f1 = 2 * hits / (support + predicted)
    tail = groups == "Tail"
    return {
        "accuracy": float(hits.sum() / support.sum()), "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)), "balanced_accuracy": float(recall.mean()),
        **{f"{g.lower()}_recall": float(recall[groups == g].mean()) for g in ("Head", "Medium", "Tail")},
        "tail_recall_excl_gl": float(recall[tail & (np.arange(CLASS_COUNT) != GL)].mean()),
        "tail_micro_recall": float(hits[tail].sum() / support[tail].sum()),
        "tail_correct": int(hits[tail].sum()), "tail_support": int(support[tail].sum()),
        "predicted_class_count": int(np.count_nonzero(predicted)), "zero_recall_class_count": int(np.count_nonzero(hits == 0)),
    }

def fit_one(family, params, seed, training, validation, groups):
    import numpy as np
    from sklearn.metrics import confusion_matrix
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    Xtr, ytr = training
    Xva, yva = validation
    model = (MLPClassifier(**params, random_state=seed) if family == "MLP"
             else make_replacement(family, params, seed))
    prep = 0.0
    if family in SCALED:
        start = time.perf_counter()
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr.astype(np.float64))
        Xva = scaler.transform(Xva.astype(np.float64))
        prep = time.perf_counter() - start
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wall, cpu = time.perf_counter(), time.process_time()
        model.fit(Xtr, ytr)
        fit, fit_cpu = time.perf_counter() - wall, time.process_time() - cpu
        wall = time.perf_counter()
        pred = np.asarray(model.predict(Xva)).ravel()
        predict = time.perf_counter() - wall
    cm = confusion_matrix(yva, pred, labels=np.arange(CLASS_COUNT))
    if cm.sum() != yva.size:
        raise ValueError("Some predictions are outside the label space")
    return {
        **summary(cm, groups), "confusion": cm.tolist(), "fit_rows": len(ytr), "scored_rows": len(yva),
        "prep_s": prep, "fit_s": fit, "predict_s": predict, "compute_total_s": prep + fit + predict,
        "fit_cpu_s": fit_cpu, "fit_avg_cpu_cores": fit_cpu / fit,
        "n_iter": np.asarray(model.n_iter_).tolist() if hasattr(model, "n_iter_") else None,
        "n_support_vectors": int(model.n_support_.sum()) if hasattr(model, "n_support_") else None,
        "warnings": [f"{type(w.message).__name__}: {w.message}" for w in caught],
        "prediction_sha256": hashlib.sha256(pred.astype("<i8", copy=False).tobytes()).hexdigest(),
    }

def runtime(plan):
    if sys.platform != "win32" or platform.python_version() != plan["python"] or version("scikit-learn") != plan["sklearn"]:
        raise ValueError("Run from the frozen native Windows tj-arxiv-cpu environment")
    for name, pin in plan["extra_versions"].items():
        if version(name) != pin:
            raise ValueError(f"Unexpected version of {name}")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != str(plan["thread_cap"]):
            raise ValueError(f"Set {name} to the frozen thread cap")
    restrict_cpu_ids(plan["cpu_ids"])

def verify_pools(plan):
    pools = thread_pools()
    if cpu_ids() != plan["cpu_ids"] or not {"openblas", "openmp"}.issubset({p["internal_api"] for p in pools}):
        raise ValueError("CPU affinity or thread pool verification failed")
    if any(p["num_threads"] > plan["thread_cap"] for p in pools):
        raise ValueError(f"Thread pool limit exceeded: {pools}")
    return pools

def save_csv(path, rows, fields):
    part = path.with_suffix(".part")
    with part.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    part.replace(path)

def rank(row):
    return (-float(row["macro_f1"]), -float(row["accuracy"]), -float(row["tail_correct"]), float(row["fit_s"]), row["id"])
