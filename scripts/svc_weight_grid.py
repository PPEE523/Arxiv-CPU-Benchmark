"""Hash-deduplicated RBF-SVC class-weight exponent and C grid on archived folds."""

import argparse
import hashlib
import json
from pathlib import Path

import joint_tuning as j
import svc_class_weights as a
import svc_refinement as s
from joint_tuning import digest_file, json_text, timestamp, write_json

SPEC = Path("configs/svc_weight_grid.json")
JOURNAL = Path("logs/svc_weight_grid_trials.jsonl")
SUMMARY = Path("results/svc_weight_grid.csv")
FOLDS = Path("results/svc_weight_grid_folds.csv")
PER_CLASS = Path("results/svc_weight_grid_per_class.csv")
ALPHAS = (0.0, 0.5, 0.65, 0.75, 0.85, 1.0)
C_VALUES = (2, 4, 8)


def weight_rule(alpha):
    if alpha == 0:
        return None
    return "balanced" if alpha == 1 else float(alpha)


def configuration_hash(params, alpha, protocol):
    from sklearn.svm import SVC

    # Represent the fold-dependent weights by their exact generating rule.
    estimator = SVC(**params, random_state=protocol["seed"]).get_params()
    estimator["C"] = float(estimator["C"])
    estimator["class_weight"] = weight_rule(alpha)
    signature = {"estimator": "sklearn.svm.SVC", "params": estimator, "protocol": protocol}
    return hashlib.sha256(json_text(signature).encode("utf-8")).hexdigest()


def archived(trace):
    return next(r for r in s.journal(Path(trace["file"])) if r["id"] == trace["id"]
                and r.get("stage") == trace["stage"] and r["status"] == "ok")

def export(grid):
    import numpy as np

    summary, folds, per_class = [], [], []
    categories = s.classes()
    for r in grid:
        key = {k: r[k] for k in ("id", "alpha", "C", "config_sha256")}
        counts = dict(r, fold_macro_f1=json_text([fold["macro_f1"] for fold in r.get("folds", [])]))
        reuse = r.get("reuse")
        if reuse:
            counts.update(reused_file=reuse["file"], reused_id=reuse["id"])
        summary.append(counts)
        if r["status"] != "ok":
            continue
        for k, fold in enumerate(r["folds"], 1):
            folds.append(dict(fold, **key, fold=k))
        cm = np.asarray(r["confusion"])
        support, predicted, tp = cm.sum(axis=1), cm.sum(axis=0), cm.diagonal()
        if cm.sum() != 28000 or not support.all():
            raise ValueError("A valid configuration must score all 28K fold rows and 40 classes")
        for c, label in enumerate(categories):
            per_class.append(dict(key, class_id=c, category=label["category"], group=label["group"], support=int(support[c]),
                                  predicted=int(predicted[c]), correct=int(tp[c]), f1=float(2*tp[c]/(support[c]+predicted[c])),
                                  recall=float(tp[c]/support[c]), precision=float(tp[c]/predicted[c]) if predicted[c] else 0.0))
    common = ("id", "alpha", "C", "config_sha256")
    j.save_csv(SUMMARY, summary, (*common, "status", "source", "reused_file", "reused_id", *j.SCORES, "fold_macro_f1",
                                 "fit_s", "predict_s", "worker_wall_s", "error"))
    j.save_csv(FOLDS, folds, (*common, "fold", "fit_rows", "scored_rows", *j.SCORES, "fit_s", "predict_s", "sample_weight_mean"))
    j.save_csv(PER_CLASS, per_class, (*common, "class_id", "category", "group", "support", "predicted", "correct",
                                     "precision", "recall", "f1"))

def run(out):
    global JOURNAL, SUMMARY, FOLDS, PER_CLASS
    JOURNAL=out/JOURNAL
    SUMMARY=out/SUMMARY
    FOLDS=out/FOLDS
    PER_CLASS=out/PER_CLASS
    for path in (JOURNAL, SUMMARY):
        path.parent.mkdir(parents=True,exist_ok=True)
    plan = j.read_json(SPEC)
    j.runtime(j.read_json(j.SPEC))
    j.verify_hashes(plan["input_sha256"])
    sha = digest_file(SPEC)
    logged = {r["config_sha256"]: r for r in s.journal(JOURNAL)} if JOURNAL.exists() else {}
    if any(r["plan_sha256"] != sha for r in logged.values()):
        raise ValueError("Grid journal does not match the frozen configuration")
    results = {}
    for entry in plan["trials"]:
        trace = entry["reuse"]
        if trace:
            r = archived(trace)
            results[entry["config_sha256"]] = dict(r, **entry, source="reused CV")
        elif entry["config_sha256"] in logged:
            results[entry["config_sha256"]] = logged[entry["config_sha256"]]
    export(results.values())
    for entry in plan["trials"]:
        code = entry["config_sha256"]
        if code in results:
            continue
        job = dict(entry, plan_sha256=sha, source="new CV")
        results[code] = a.execute_trial(job, plan["timeout_s"], JOURNAL, worker_path=Path(__file__).resolve())
        export(results.values())
    export(results[r["config_sha256"]] for r in plan["trials"])
    j.verify_hashes(plan["input_sha256"])
    print("COMPLETE", timestamp(), len(results), "unique configurations", sum(r["status"] == "ok" for r in results.values()), "valid", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/weight_grid"))
    parser.add_argument("--worker",help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        job = json.loads(args.worker)
        plan = j.read_json(SPEC)
        j.runtime(j.read_json(j.SPEC))
        if configuration_hash(dict(plan["params"], C=job["C"]),job["alpha"],plan["protocol"]) != job["config_sha256"]:
            raise ValueError("Worker configuration differs from frozen SHA-256")
        if job["weight_rule"] != weight_rule(job["alpha"]):
            raise ValueError("Worker weight rule differs from frozen alpha")
        a.fit_worker(job,plan_path=SPEC)
    else:
        # The local index archive must have been regenerated by phase_02_protocol.py.
        import msvcrt
        with Path("data/local/svc_weight_grid.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            run(args.out.resolve())


if __name__ == "__main__":
    main()
