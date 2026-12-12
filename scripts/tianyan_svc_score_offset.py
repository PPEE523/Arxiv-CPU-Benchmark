"""One preregistered score-offset comparison on the frozen arxiv_cpu folds."""
from argparse import ArgumentParser
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import warnings

METRICS = ("accuracy", "macro_f1", "tail_recall")
PREDICTORS = ("native", "rho0", "rho1")
BASELINE_ID = "alpha0.5-C2"
SOURCE_CHAT = "6b113eb6-5ec8-83ec-aaa1-cfa321c6209f"
RESULT = Path("results/tianyan_svc_score_offset.csv")
VERIFY = Path("logs/tianyan_svc_score_offset_verification.json")


def run(root, destination):
    sys.dont_write_bytecode = True
    os.chdir(root)
    sys.path.insert(0, str(root / "scripts"))
    import joint_tuning as joint

    plan = joint.read_json(joint.SPEC)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, str(plan["thread_cap"]))
    joint.runtime(plan)
    import numpy as np
    import sklearn
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from benchmark_baseline import digest
    import svc_weight_grid as weight_grid

    if any((destination / p).exists() for p in (RESULT, VERIFY)):
        raise FileExistsError("A result or verification file already exists; inspect before running")
    source = joint.read_json(weight_grid.SPEC)
    protected = dict(source["input_sha256"])
    for p in (weight_grid.SPEC, Path("results/reference/svc_weight_grid.csv")):
        protected[p.as_posix()] = joint.digest_file(p)
    joint.verify_hashes(protected)
    if source["protocol"]["folds"] != plan["folds"]:
        raise ValueError("Weight grid and joint tuning fold protocols differ")

    entry = next(row for row in source["trials"] if row["id"] == BASELINE_ID)
    params = dict(source["params"], C=entry["C"])
    if (entry["alpha"], entry["weight_rule"], params["C"], params["gamma"], params["kernel"]) != (0.5, 0.5, 2, 0.0078125, "rbf"):
        raise ValueError("Unexpected baseline or weight rule")
    if weight_grid.configuration_hash(params, entry["alpha"], source["protocol"]) != entry["config_sha256"]:
        raise ValueError("Baseline configuration signature mismatch")
    archived = joint.read_json("results/reference/svc_anchor.json")
    if (archived["status"] != "ok" or len(archived["folds"]) != 3
            or archived["config_sha256"] != entry["config_sha256"]
            or archived["plan_sha256"] != source["original_plan_sha256"]):
        raise ValueError("Missing an exact, verified historical native baseline")
    archived_summary = next(r for r in joint.csv_rows("results/reference/svc_weight_grid.csv") if r["id"] == BASELINE_ID)
    for k in METRICS:
        if not math.isclose(archived[k], float(archived_summary[k]), rel_tol=1e-14):
            raise ValueError(f"Archived baseline journal and grid disagree for {k}")

    values, groups = joint.data(outer=False)
    [(X, y)] = values
    if X.shape != (28000, 128) or np.count_nonzero(groups == "Tail") != 10:
        raise ValueError("Unexpected feature shape or tail group")
    pools = joint.verify_pools(plan)
    labels = np.arange(joint.CLASS_COUNT)
    reports, folded, details = [], [], []
    models = 0
    for fold, ((tr, va), fixed, old) in enumerate(zip(joint.partitions(y, plan["seed"]), plan["folds"], archived["folds"]), 1):
        if (digest(tr), digest(va)) != (fixed["train_sha256"], fixed["val_sha256"]):
            raise ValueError(f"Fold {fold} hashes differ")
        yt, yv = y[tr], y[va]
        counts = np.bincount(yt, minlength=joint.CLASS_COUNT)
        if not counts.all() or not np.array_equal(counts, old["train_support"]):
            raise ValueError(f"Fold {fold} train counts differ from weight grid")
        w = counts.astype(np.float64) ** -0.5
        w /= np.dot(counts, w) / len(tr)
        if not np.allclose(w, old["class_weights"], rtol=1e-13, atol=1e-13):
            raise ValueError(f"Fold {fold} weight normalization differs")
        scaler = StandardScaler()
        Xt = scaler.fit_transform(X[tr].astype(np.float64))
        Xv = scaler.transform(X[va].astype(np.float64))
        clf = SVC(**params, random_state=plan["seed"], class_weight=dict(zip(labels.tolist(), w.tolist())))
        if clf.decision_function_shape != "ovr" or clf.break_ties:
            raise ValueError("Expected OvR scores with original native predict tie policy")
        print(f"Fold {fold}: train {len(tr)}, validate {len(va)}", flush=True)
        t = time.perf_counter()
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            clf.fit(Xt, yt)
        models += 1
        fit_s = time.perf_counter() - t
        del Xt
        t = time.perf_counter()
        native = clf.predict(Xv)
        native_s = time.perf_counter() - t
        native_fingerprint = hashlib.sha256(native.astype("<i8", copy=False).tobytes()).hexdigest()
        native_cm = np.bincount(yv*joint.CLASS_COUNT+native,minlength=joint.CLASS_COUNT**2).reshape(joint.CLASS_COUNT,-1)
        if native_fingerprint != old["prediction_sha256"] or not np.array_equal(native_cm, old["confusion"]):
            raise ValueError(f"Fold {fold} native predictions differ from archived baseline")
        t = time.perf_counter()
        scores = clf.decision_function(Xv)
        score_s = time.perf_counter() - t
        if not np.array_equal(np.sort(clf.classes_), labels) or scores.shape != (len(va), len(clf.classes_)):
            raise ValueError(f"Fold {fold} OvR score columns do not match classes_")
        if not np.isfinite(scores).all():
            raise ValueError(f"Fold {fold} non-finite OvR scores")
        pi = counts[clf.classes_] / len(tr)
        log_pi = np.log(pi)
        span = log_pi.max()-log_pi.min()
        offset = (log_pi.max()-log_pi)/span if span else np.zeros_like(pi)
        rho0 = clf.classes_[scores.argmax(axis=1)]
        rho1 = clf.classes_[(scores+offset).argmax(axis=1)]
        # sklearn 1.6.1 adds a bounded confidence term of magnitude below 1/3 to integer votes.
        votes = np.rint(scores).astype(np.int64)
        vote_max = votes.max(axis=1,keepdims=True)
        vote_ties = np.sum(votes == vote_max, axis=1) > 1
        mismatch = native != rho0
        if np.any(mismatch & ~vote_ties):
            raise ValueError(f"Fold {fold} native/argmax differences outside OvO top-vote ties")
        counts_changed = int(np.count_nonzero(rho0 != rho1))
        matrices = {"native": native_cm}
        for name, pred in (("rho0",rho0),("rho1",rho1)):
            matrices[name] = np.bincount(yv*joint.CLASS_COUNT+pred,minlength=joint.CLASS_COUNT**2).reshape(joint.CLASS_COUNT,-1)
        folded.append(matrices)
        row = {name:joint.summary(cm,groups) for name, cm in matrices.items()}
        reports.append(row)
        details.append(dict(fold=fold, train_n=len(tr), validation_n=len(va), native_mismatch=int(mismatch.sum()),
                            top_vote_ties=int(vote_ties.sum()), rho_changed_labels=counts_changed,
                            fit_s=fit_s, native_predict_s=native_s, score_s=score_s,
                            warnings=[f"{n.category.__name__}: {n.message}" for n in notes],
                            native_prediction_sha256=native_fingerprint, native_matches_archive=True))
        print(f"Fold {fold}: baseline verified; native/argmax differences {int(mismatch.sum())}; "
              f"Macro-F1 {row['rho0']['macro_f1']:.8f} -> {row['rho1']['macro_f1']:.8f}",flush=True)

    pooled_cm = {name:sum(f[name] for f in folded) for name in PREDICTORS}
    if not np.array_equal(pooled_cm["native"],archived["confusion"]):
        raise ValueError("Pooled native baseline differs from the archive")
    pooled = {name:joint.summary(cm,groups) for name, cm in pooled_cm.items()}
    mean = {name:{key:sum(f[name][key] for f in reports)/len(reports) for key in METRICS} for name in PREDICTORS}
    delta_mean = {key:mean["rho1"][key]-mean["rho0"][key] for key in METRICS}
    positive = sum(f["rho1"]["macro_f1"] > f["rho0"]["macro_f1"] for f in reports)
    rules = {"two_macro_f1_positive_folds":positive>=2, "mean_macro_f1_higher":delta_mean["macro_f1"]>0,
             "mean_tail_recall_higher":delta_mean["tail_recall"]>0, "mean_accuracy_within_0_005":delta_mean["accuracy"]>=-0.005}
    result = destination/RESULT
    verified = destination/VERIFY
    result.parent.mkdir(parents=True,exist_ok=True)
    verified.parent.mkdir(parents=True,exist_ok=True)
    joint.verify_hashes(protected)
    summary = []
    for scope, obj in [(f"fold_{i}",r) for i,r in enumerate(reports,1)]+[("mean_of_folds",mean),("pooled_oof",pooled)]:
        flat = {"scope":scope}
        flat.update({f"{name}_{m}":obj[name][m] for name in PREDICTORS for m in METRICS})
        flat.update({f"delta_{m}":obj["rho1"][m]-obj["rho0"][m] for m in METRICS})
        summary.append(flat)
    with result.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    verification = {"source":"天研建议，由源聊天转交；指标来自本次实际对照", "source_chat":SOURCE_CHAT,
                    "reference":BASELINE_ID,"reference_config_sha256":entry["config_sha256"],"code_sha256":joint.digest_file(Path(__file__).resolve()),
                    "params":params,"training_weight_alpha":entry["alpha"],"rho":[0,1],"fit_calls":models,"rows":int(len(y)),
                    "version":{"python":platform.python_version(),"sklearn":sklearn.__version__},"cpu_affinity":joint.cpu_ids(),"thread_pools":pools,
                    "protected_hashes_verified":len(protected),"partition_folds":plan["folds"],"fold_details":details,
                    "positive_macro_f1_folds":positive,"threshold_checks":rules,"passed":all(rules.values()),
                    "native_mismatch_total":sum(f["native_mismatch"] for f in details),"mismatches_all_top_vote_ties":True,
                    "native_pooled":{"accuracy":pooled["native"]["accuracy"],"macro_f1":pooled["native"]["macro_f1"],
                                     "tail_recall":pooled["native"]["tail_recall"]},"mean_delta":delta_mean,
                    "pooled_counts":{"native":pooled["native"]["tail_correct"],"rho0":pooled["rho0"]["tail_correct"],
                                     "rho1":pooled["rho1"]["tail_correct"],"tail_support":pooled["native"]["tail_support"]},
                    "results_sha256":joint.digest_file(result),
                    "policy":"Fold-training frequency and normalization only; held-out fold prediction only; individual records not exported"}
    with verified.open("x",encoding="utf-8") as f:
        json.dump(verification,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print(f"Completed {models} fits; threshold checks: {rules}",flush=True)


def main():
    parser=ArgumentParser()
    default=Path(__file__).resolve().parents[1]
    parser.add_argument("--repo",type=Path,default=default)
    parser.add_argument("--out",type=Path,default=Path("runs/tianyan_28k"))
    args=parser.parse_args()
    root=args.repo.resolve()
    run(root,args.out.resolve() if args.out else root)


if __name__ == "__main__":
    main()
