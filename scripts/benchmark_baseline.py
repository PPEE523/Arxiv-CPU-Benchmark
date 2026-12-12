"""Run the teacher benchmark with explicit paths and incremental evidence files."""

import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import time

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from cpu_runtime import thread_pools


FIELDS = (
    "case_id", "task", "model", "split", "train_n", "test_n", "teacher_setting",
    "n_jobs", "openblas_threads", "openmp_threads", "status", "fit_s", "predict_s",
    "fit_cpu_s", "fit_avg_cpu_cores", "metric", "score", "n_iter", "sampled_nodes",
    "graph_nodes", "graph_edges", "omitted_isolates", "communities", "mean_tree_nodes",
    "mean_tree_depth", "params_json", "note",
)


def digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def forest_classifier(**kwargs):
    return RandomForestClassifier(n_estimators=150, random_state=42, min_samples_leaf=5, **kwargs)


def forest_regressor():
    return RandomForestRegressor(n_estimators=150, random_state=42, min_samples_leaf=5, max_features="sqrt")


class Benchmark:
    def __init__(self, log, results, pools):
        self.log = log
        self.csv = csv.DictWriter(results, fieldnames=FIELDS)
        self.results = results
        self.csv.writeheader()
        self.results.flush()
        self.failed = 0
        self.openblas = self.thread_limits(pools, "openblas")
        self.openmp = self.thread_limits(pools, "openmp")

    @staticmethod
    def thread_limits(pools, backend):
        return ",".join(map(str, sorted({pool["num_threads"] for pool in pools if pool["internal_api"] == backend})))

    def run(self, case_id, task, model, operation, **metadata):
        row = dict(case_id=case_id, task=task, model=model, openblas_threads=self.openblas,
                   openmp_threads=self.openmp, **metadata)
        self.log.info("START %s | %s", case_id, json.dumps(row, ensure_ascii=False))
        try:
            operation(row)
            row["status"] = "ok"
        except Exception as error:
            self.failed += 1
            row["status"] = "failed"
            row["note"] = " | ".join(filter(None, (row.get("note"), type(error).__name__ + ": " + str(error))))
            self.log.exception("FAILED %s", case_id)
        self.csv.writerow(row)
        self.results.flush()
        self.log.info("RESULT %s", json.dumps(row, ensure_ascii=False, allow_nan=False))

    def supervised(self, case_id, task, estimator, train, test, split, teacher_setting,
                   *, requested_jobs=None, diagnostic=False):
        Xtr, ytr = train
        Xte, yte = test
        params = estimator.get_params()
        note = ""
        if requested_jobs is not None:
            if "n_jobs" in params:
                estimator.set_params(n_jobs=requested_jobs)
                params = estimator.get_params()
            else:
                note = f"Teacher n_jobs={requested_jobs} is unsupported; OpenMP limit unchanged"
                self.log.warning("%s | %s", case_id, note)

        def fit_and_score(row):
            start_cpu = time.process_time()
            start = time.perf_counter()
            estimator.fit(Xtr, ytr)
            row["fit_s"] = time.perf_counter() - start
            row["fit_cpu_s"] = time.process_time() - start_cpu
            row["fit_avg_cpu_cores"] = row["fit_cpu_s"] / row["fit_s"]
            if hasattr(estimator, "n_iter_"):
                row["n_iter"] = json.dumps(np.asarray(estimator.n_iter_).tolist())
            if diagnostic:
                row["mean_tree_nodes"] = float(np.mean([tree.tree_.node_count for tree in estimator.estimators_]))
                row["mean_tree_depth"] = float(np.mean([tree.tree_.max_depth for tree in estimator.estimators_]))
                return
            start = time.perf_counter()
            predicted = estimator.predict(Xte)
            row["predict_s"] = time.perf_counter() - start
            scorer = r2_score if task == "regression" else accuracy_score
            row["metric"] = "R2" if task == "regression" else "accuracy"
            score = float(scorer(yte, predicted))
            if not np.isfinite(score):
                raise ValueError("Score is non-finite")
            row["score"] = score

        self.run(case_id, task, type(estimator).__name__, fit_and_score, split=split,
                 train_n=len(Xtr), test_n=len(Xte), teacher_setting=teacher_setting,
                 n_jobs=params.get("n_jobs"), params_json=json.dumps(params, sort_keys=True), note=note)


def execute(bench, base):
    def raw(name):
        return pd.read_csv(base / "raw" / f"{name}.csv.gz", header=None)

    log = bench.log
    start = time.perf_counter()
    X = raw("node-feat").to_numpy(np.float32)
    y = raw("node-label").to_numpy().ravel().astype(int)
    year = raw("node_year").to_numpy().ravel().astype(float)
    log.info("Loaded X=%s labels=%d years=%d | %.3f s", X.shape, len(y), len(year), time.perf_counter() - start)

    rs = np.random.RandomState(42)
    idx = rs.choice(X.shape[0], 50000, replace=False)
    Xs, ys, yr = X[idx], y[idx], year[idx]
    tr, te = train_test_split(np.arange(len(idx)), test_size=0.3, stratify=ys, random_state=42)
    tr2, te2 = train_test_split(np.arange(len(idx)), test_size=0.3, random_state=42)
    log.info("SPLIT subset n=%d train=%d test=%d overlap=%d classes(train/test)=%d/%d | sample=%s train=%s test=%s",
             len(idx), len(tr), len(te), len(np.intersect1d(tr, te)), len(np.unique(ys[tr])),
             len(np.unique(ys[te])), digest(idx), digest(idx[tr]), digest(idx[te]))
    log.info("SPLIT unused tr2/te2 train=%d test=%d | train=%s test=%s",
             len(tr2), len(te2), digest(idx[tr2]), digest(idx[te2]))
    scaler = StandardScaler()
    Xtr64 = scaler.fit_transform(Xs[tr].astype(np.float64))
    Xte64 = scaler.transform(Xs[te].astype(np.float64))
    cls_train, cls_test = (Xs[tr], ys[tr]), (Xs[te], ys[te])
    reg_train, reg_test = (Xs[tr], yr[tr]), (Xs[te], yr[te])
    scaled_train, scaled_test = (Xtr64, ys[tr]), (Xte64, ys[te])
    sub_split = "random_stratified_50k"

    rf_clf = forest_classifier()
    for jobs in (1, 2, 4):
        bench.supervised(f"rf_cls_{jobs}", "classification", rf_clf, cls_train, cls_test, sub_split,
                         f"n_jobs={jobs}", requested_jobs=jobs)

    mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, early_stopping=True, n_iter_no_change=20,
                        learning_rate_init=3e-4, alpha=1e-3, random_state=42)
    bench.supervised("mlp", "classification", mlp, scaled_train, scaled_test, sub_split,
                     "single thread (label only)")
    lr = LogisticRegression(solver="saga", max_iter=300, tol=1e-3, C=0.1, n_jobs=4, random_state=42)
    bench.supervised("logreg_saga", "classification", lr, scaled_train, scaled_test, sub_split, "n_jobs=4")

    rf_reg = forest_regressor()
    for jobs in (1, 2, 4):
        bench.supervised(f"rf_reg_{jobs}", "regression", rf_reg, reg_train, reg_test, sub_split,
                         f"n_jobs={jobs}", requested_jobs=jobs)
    bench.supervised("rf_cls_tree_diagnostic", "diagnostic", forest_classifier(), cls_train,
                     (X[0:0], y[0:0]), sub_split, "default n_jobs", diagnostic=True)
    bench.supervised("rf_reg_tree_diagnostic", "diagnostic", forest_regressor(), reg_train,
                     (X[0:0], year[0:0]), sub_split, "default n_jobs", diagnostic=True)

    hgbr = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, early_stopping=True,
                                        validation_fraction=0.1, n_iter_no_change=20, random_state=42)
    for jobs in (1, 2, 4):
        bench.supervised(f"hgbr_label_{jobs}", "regression", hgbr, reg_train, reg_test, sub_split,
                         f"n_jobs={jobs} (label only)", requested_jobs=jobs)

    tr_full, te_full = train_test_split(np.arange(X.shape[0]), test_size=0.2, stratify=y, random_state=42)
    log.info("SPLIT full train=%d test=%d overlap=%d classes(train/test)=%d/%d | train=%s test=%s",
             len(tr_full), len(te_full), len(np.intersect1d(tr_full, te_full)), len(np.unique(y[tr_full])),
             len(np.unique(y[te_full])), digest(tr_full), digest(te_full))
    bench.supervised("rf_cls_full", "classification", forest_classifier(n_jobs=2), (X[tr_full], y[tr_full]),
                     (X[te_full], y[te_full]), "random_stratified_full", "n_jobs=2")

    def find_communities(row):
        edges = pd.read_csv(base / "raw/edge.csv.gz", header=None, usecols=[0, 1],
                            dtype={0: np.int64, 1: np.int64}).to_numpy()
        nodes = rs.choice(X.shape[0], 30000, replace=False)
        log.info("SPLIT Louvain sampled=%d | sample=%s", len(nodes), digest(nodes))
        mask = np.isin(edges[:, 0], nodes) & np.isin(edges[:, 1], nodes)
        graph = nx.Graph()
        graph.add_edges_from(edges[mask].tolist())
        row.update(sampled_nodes=len(nodes), graph_nodes=graph.number_of_nodes(),
                   graph_edges=graph.number_of_edges(), omitted_isolates=len(nodes) - graph.number_of_nodes())
        start_cpu = time.process_time()
        start = time.perf_counter()
        communities = nx.community.louvain_communities(graph, seed=42)
        row["fit_s"] = time.perf_counter() - start
        row["fit_cpu_s"] = time.process_time() - start_cpu
        row["fit_avg_cpu_cores"] = row["fit_cpu_s"] / row["fit_s"]
        row["communities"] = len(communities)
        row["metric"] = "modularity"
        row["score"] = nx.community.modularity(graph, communities)

    bench.run("louvain", "community", "NetworkX Louvain", find_communities, split="random_30k_edge_only",
              teacher_setting="single thread", params_json=json.dumps({"seed": 42, "resolution": 1,
                                                                        "threshold": 1e-7, "weight": "weight"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/arxiv"))
    parser.add_argument("--log", type=Path, default=Path("logs/benchmark.log"))
    parser.add_argument("--results", type=Path, default=Path("results/baseline_results.csv"))
    args = parser.parse_args()
    for path in (args.log, args.results):
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.log.exists() or args.results.exists() or args.log.resolve() == args.results.resolve():
        parser.error("--log and --results must name distinct new files")
    with args.log.open("x", encoding="utf-8", buffering=1) as log_file, \
            args.results.open("x", encoding="utf-8", newline="") as results:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(log_file), logging.StreamHandler()])
        logging.captureWarnings(True)
        log = logging.getLogger("baseline")
        pools = thread_pools()
        log.info("START benchmark | logical_cpus=%s | data=%s | seed=42 | tz=%s", os.cpu_count(), args.data_dir,
                 time.strftime("%Z"))
        log.info("THREADS env=%s | pools=%s", {name: os.environ.get(name) for name in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_DYNAMIC"
        )}, json.dumps(pools))
        bench = Benchmark(log, results, pools)
        start = time.perf_counter()
        try:
            execute(bench, args.data_dir)
        except Exception:
            log.exception("Benchmark aborted before completing the roster")
            raise SystemExit(1)
        log.info("END benchmark | failed=%d | elapsed_s=%.3f", bench.failed, time.perf_counter() - start)
        return int(bench.failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
