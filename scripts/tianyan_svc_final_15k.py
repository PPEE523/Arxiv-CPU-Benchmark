"""Final one-shot 35K/15K acceptance of the frozen Tianyan SVC score offset."""
from argparse import ArgumentParser
import csv
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
import warnings

CONFIG = Path("configs/tianyan_svc_final_15k.json")
RESULT = Path("results/tianyan_svc_final_15k.csv")
VERIFY = Path("logs/tianyan_svc_final_15k_verification.json")
SOURCE_CHAT = "6b113eb6-5ec8-83ec-aaa1-cfa321c6209f"
BASE = "alpha0.5-C2"
TRAIN = "teacher_train_35k"
TEST = "teacher_test_15k"
SAMPLE = "sample_50k"
MEASURES = ("accuracy", "macro_f1", "tail_recall", "tail_correct", "tail_support")


def literal_teacher_mlp(file):
    params = json.loads(file.read_text(encoding="utf-8"))["params"]
    params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return params


def write_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check_split(joint, np):
    from benchmark_baseline import digest
    from phase_02_protocol import raw
    from sklearn.model_selection import train_test_split

    protocol = joint.read_json(joint.PROTOCOL)
    if protocol["seed"] != 42:
        raise ValueError("Teacher split seed differs")
    labels = raw("node-label").ravel().astype(np.int64)
    sample = np.random.RandomState(42).choice(len(labels), 50000, replace=False)
    loc_train, loc_test = train_test_split(np.arange(50000), test_size=.3, stratify=labels[sample], random_state=42)
    rebuilt = {SAMPLE: sample, TRAIN: sample[loc_train], TEST: sample[loc_test]}
    with np.load(protocol["local_index_archive"], allow_pickle=False) as f:
        for name, ids in rebuilt.items():
            if not np.array_equal(ids, f[name]) or digest(ids) != protocol["sha256"][name]:
                raise ValueError(f"Recreated teacher split differs for {name}")
    line = next(line for line in Path(protocol["phase1_hash_reference"]).read_text(encoding="utf-8").splitlines()
                if " INFO SPLIT subset " in line)
    teacher_hashes = dict(re.findall(r"(sample|train|test)=([a-f0-9]{64})", line))
    hashes = {name: digest(ids) for name, ids in rebuilt.items()}
    if teacher_hashes != {"sample":hashes[SAMPLE],"train":hashes[TRAIN],"test":hashes[TEST]}:
        raise ValueError("Teacher log split hashes differ")
    if len(loc_train) != 35000 or len(loc_test) != 15000 or np.intersect1d(loc_train,loc_test).size:
        raise ValueError("Unexpected 35K/15K size or overlap")
    return hashes, rebuilt[TRAIN], rebuilt[TEST], labels


def freeze(joint, root, output, np):
    import svc_refinement as ref
    import svc_weight_grid as grid
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier

    if any((root/path).exists() for path in (CONFIG, RESULT, VERIFY)):
        raise FileExistsError("Existing final acceptance files in project; audit before starting")
    grid_plan = joint.read_json(grid.SPEC)
    prior = joint.read_json("results/reference/tianyan_28k_verification.json")
    anchor = next(t for t in grid_plan["trials"] if t["id"] == BASE)
    svc_params = dict(grid_plan["params"], C=anchor["C"], random_state=grid_plan["seed"])
    if (anchor["alpha"], svc_params["C"], svc_params["gamma"], svc_params["kernel"]) != (0.5,2,0.0078125,"rbf"):
        raise ValueError("Frozen SVC parameters unexpectedly changed")
    if (not prior["passed"] or prior["reference_config_sha256"] != anchor["config_sha256"]
         or prior["training_weight_alpha"] != 0.5 or prior["rho"] != [0,1]):
        raise ValueError("Existing OOF offset experiment failed provenance verification")
    ova = SVC(**svc_params).get_params()
    if ova["decision_function_shape"] != "ovr" or ova["break_ties"]:
        raise ValueError("Unexpected SVC score/tie policy")
    mlp_params = literal_teacher_mlp(root / "configs/teacher_mlp.json")
    expected_mlp = dict(hidden_layer_sizes=(128,),max_iter=500,early_stopping=True,n_iter_no_change=20,
                        learning_rate_init=3e-4,alpha=1e-3,random_state=42)
    if mlp_params != expected_mlp:
        raise ValueError("Teacher MLP hyperparameters differ from expected archived script")
    protected = dict(grid_plan["input_sha256"])
    for source in (grid.SPEC,
                   Path("results/reference/svc_weight_grid.csv"), Path("results/reference/tianyan_svc_score_offset.csv"),
                   Path("results/reference/tianyan_28k_verification.json")):
        protected[source.as_posix()] = joint.digest_file(source)
    if protected["results/reference/tianyan_svc_score_offset.csv"] != prior["results_sha256"]:
        raise ValueError("Archived OOF CSV hash differs")
    joint.verify_hashes(protected)
    hashes, _, _, _ = check_split(joint,np)
    groups = ref.classes()
    tails = [{"id":int(r["class_id"]),"name":r["category"]} for r in groups if r["group"] == "Tail"]
    if len(groups)!=40 or len(tails)!=10:
        raise ValueError("Invalid archived 40-class tail group")
    runtime = joint.read_json(joint.SPEC)
    config = {
        "source":"用户冻结的 15K 最终验收；分数偏移来自经转交的天研建议","source_chat":SOURCE_CHAT,
        "frozen_at":joint.timestamp(),"entry_sha256":joint.digest_file(Path(__file__).resolve()),
        "input_sha256":protected,"split_sha256":hashes,"split_seed":42,"fit_rows":35000,"test_rows":15000,
        "test_history":"The original teacher held-out test was scored in Phase 1; it was not used in later selection.",
        "tail_groups":tails,"tail_source":"Frozen 28K random_50k taxonomy in results/class_groups.csv.",
        "standardization":"Existing features float32 -> float64; shared StandardScaler.fit_transform on original 35K, transform 15K once.",
        "mlp_params":mlp_params,"mlp_resolved_params":MLPClassifier(**mlp_params).get_params(),
        "svc_params":svc_params,"svc_resolved_params_except_weight":ova,"class_weight_alpha":0.5,
        "weight_normalization":"n_c**(-0.5), divided by mean training-sample weight on 35K",
        "rho":[0,1],"offset":"(max(log pi)-log pi[c])/(max(log pi)-min(log pi)) from original 35K, else zero; classes_ order.",
        "cpu_ids":runtime["cpu_ids"],"thread_cap":runtime["thread_cap"],"baseline_config_sha256":anchor["config_sha256"],
        "timing":"Each fit is timed once, excluding I/O and scaling. Shared decision_function on 15K once; "
                 "rho paths report its time once per standalone path, plus distinct score-to-label time. "
                 "Shared test transform is reported separately; end-to-end includes that transform."
    }
    write_new(output/CONFIG, config)
    print(f"Frozen before fitting. 35K SHA-256 {hashes[TRAIN]}; 15K SHA-256 {hashes[TEST]}",flush=True)


def timed_fit(model, X, y):
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        start = time.perf_counter()
        model.fit(X,y)
        elapsed = time.perf_counter()-start
    return elapsed,[f"{w.category.__name__}: {w.message}" for w in observed]


def evaluate(joint, root, output, np):
    import svc_refinement as ref
    from phase_02_protocol import raw
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import sklearn

    settings = joint.read_json(output/CONFIG)
    if any((path/c).exists() for path in {root, output} for c in (RESULT,VERIFY)):
        raise FileExistsError("Existing final results; verify them instead of repeating 15K")
    if settings["entry_sha256"] != joint.digest_file(Path(__file__).resolve()):
        raise ValueError("Acceptance entry changed after protocol freeze")
    joint.verify_hashes(settings["input_sha256"])
    hashes, train, test, labels = check_split(joint,np)
    if hashes != settings["split_sha256"]:
        raise ValueError("Frozen split hashes differ from run")
    groups = np.array([r["group"] for r in ref.classes()])
    if np.flatnonzero(groups=="Tail").tolist() != [r["id"] for r in settings["tail_groups"]]:
        raise ValueError("Frozen tail classes differ")
    X = raw("node-feat")
    X_train = X[train].astype(np.float32).astype(np.float64)
    X_test = X[test].astype(np.float32).astype(np.float64)
    del X
    y_train, y_test = labels[train], labels[test]
    if X_train.shape != (35000,128) or X_test.shape != (15000,128):
        raise ValueError("Feature dimensions differ")
    if len(np.unique(y_train))!=40 or len(np.unique(y_test))!=40:
        raise ValueError("Expected all 40 classes in both teacher splits")
    pools = joint.verify_pools(joint.read_json(joint.SPEC))
    counts = np.bincount(y_train,minlength=joint.CLASS_COUNT)
    weights = counts.astype(np.float64) ** -settings["class_weight_alpha"]
    weights /= np.dot(counts,weights)/len(y_train)
    if not math.isclose(float(np.dot(counts,weights)/len(y_train)),1.0,rel_tol=1e-14):
        raise ValueError("Training weights do not average one")
    t = time.perf_counter()
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    scale_train_s = time.perf_counter()-t
    teacher_params = dict(settings["mlp_params"])
    teacher_params["hidden_layer_sizes"] = tuple(teacher_params["hidden_layer_sizes"])
    mlp = MLPClassifier(**teacher_params)
    svc = SVC(**settings["svc_params"], class_weight={i:float(w) for i,w in enumerate(weights)})
    print("Fitting teacher MLP once on 35K",flush=True)
    mlp_fit, mlp_warnings = timed_fit(mlp,X_train,y_train)
    print("Fitting weighted RBF-SVC once on the same 35K",flush=True)
    svc_fit, svc_warnings = timed_fit(svc,X_train,y_train)
    del X_train
    if not np.array_equal(svc.classes_,np.arange(joint.CLASS_COUNT)):
        raise ValueError("Unexpected SVC class alignment")
    if not np.allclose(svc.class_weight_,weights,rtol=1e-13,atol=1e-13):
        raise ValueError("SVC effective weights differ")
    log_pi = np.log(counts[svc.classes_] / len(y_train))
    span = log_pi.max()-log_pi.min()
    offset = (log_pi.max()-log_pi)/span if span else np.zeros_like(log_pi)
    t = time.perf_counter()
    X_test = scaler.transform(X_test)
    scale_test_s = time.perf_counter()-t
    print("Scoring final 15K: MLP predict, SVC native predict, then one shared OvR score call",flush=True)
    t = time.perf_counter()
    p_mlp = mlp.predict(X_test)
    mlp_pred = time.perf_counter()-t
    t = time.perf_counter()
    p_svc = svc.predict(X_test)
    svc_pred = time.perf_counter()-t
    t = time.perf_counter()
    scores = svc.decision_function(X_test)
    decision_s = time.perf_counter()-t
    if scores.shape!=(15000,len(svc.classes_)) or not np.isfinite(scores).all():
        raise ValueError("Invalid final OvR score shape or value")
    t = time.perf_counter()
    p0 = svc.classes_[scores.argmax(axis=1)]
    decode_0_s = time.perf_counter()-t
    t = time.perf_counter()
    p1 = svc.classes_[(scores+offset).argmax(axis=1)]
    decode_1_s = time.perf_counter()-t

    # OvR scores from sklearn 1.6.1 add a bounded (<1/3) confidence to integer OvO votes.
    votes = np.rint(scores).astype(np.int64)
    top_ties = (votes == votes.max(axis=1,keepdims=True)).sum(axis=1)>1
    mismatch = p_svc != p0
    if np.any(mismatch & ~top_ties):
        raise ValueError("Unexpected native/argmax difference away from top OvO vote ties")
    rows = []
    for name, pred, fit, predict, decision, decode in (
        ("teacher_mlp",p_mlp,mlp_fit,mlp_pred,0.0,0.0),
        ("weighted_svc_native",p_svc,svc_fit,svc_pred,0.0,0.0),
        ("weighted_svc_rho0",p0,svc_fit,0.0,decision_s,decode_0_s),
        ("weighted_svc_rho1",p1,svc_fit,0.0,decision_s,decode_1_s),
    ):
        cm=np.bincount(y_test*joint.CLASS_COUNT+pred,minlength=joint.CLASS_COUNT**2).reshape(joint.CLASS_COUNT,-1)
        if cm.sum()!=15000:
            raise ValueError(f"Unexpected test coverage for {name}")
        stats=joint.summary(cm,groups)
        total=predict+decision+decode
        rows.append(dict(model=name, **{k:stats[k] for k in MEASURES},
                         fit_s=fit,native_predict_s=predict,shared_decision_s=decision,decode_s=decode,
                         inference_s=total,shared_test_transform_s=scale_test_s,inference_with_transform_s=total+scale_test_s))
    rho1=rows[-1]
    delta = lambda r: {k:rho1[k]-r[k] for k in ("accuracy","macro_f1","tail_recall","tail_correct")}
    joint.verify_hashes(settings["input_sha256"])
    result=output/RESULT
    result.parent.mkdir(parents=True,exist_ok=True)
    with result.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    verification={
        "config_sha256":joint.digest_file(output/CONFIG),"results_sha256":joint.digest_file(result),"split_sha256":hashes,
        "fit_calls":{"teacher_mlp":1,"weighted_svc":1},"prediction_calls":{"mlp_predict":1,"svc_predict":1,"svc_decision_function":1},
        "fit_warnings":{"mlp":mlp_warnings,"svc":svc_warnings},"mlp_epochs":int(mlp.n_iter_),
        "support_vectors":int(svc.n_support_.sum()),"train_sample_mean_weight":float(np.dot(counts,weights)/len(y_train)),
        "native_rho0_mismatch":int(np.sum(mismatch)),"mismatches_outside_top_vote_ties":0,"top_vote_ties":int(np.sum(top_ties)),
        "rho1_rho0_changed":int(np.count_nonzero(p1!=p0)),"delta_rho1_vs_rho0":delta(rows[-2]),
        "delta_rho1_vs_native":delta(rows[1]),"shared_train_standardization_s":scale_train_s,"shared_test_transform_s":scale_test_s,
        "runtime":{"python":platform.python_version(),"sklearn":sklearn.__version__,"cpu_affinity":joint.cpu_ids(),"thread_pools":pools},
        "protected_hashes_verified":len(settings["input_sha256"]),"fit_test_overlap":0,"finished_at":joint.timestamp()
    }
    write_new(output/VERIFY,verification)
    print(f"Completed one final acceptance; native/rho0 differences {verification['native_rho0_mismatch']}, all top-vote ties.",flush=True)
    print(f"rho1 - rho0: {verification['delta_rho1_vs_rho0']}",flush=True)


def main():
    p=ArgumentParser()
    p.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--out",type=Path,default=Path("runs/tianyan_15k"))
    p.add_argument("--freeze",action="store_true")
    args=p.parse_args()
    root=args.repo.resolve()
    output=args.out.resolve() if args.out else root
    sys.dont_write_bytecode=True
    os.chdir(root)
    sys.path.insert(0,str(root/"scripts"))
    import joint_tuning as joint

    plan=joint.read_json(joint.SPEC)
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name,str(plan["thread_cap"]))
    joint.runtime(plan)
    import numpy as np

    if args.freeze:
        freeze(joint,root,output,np)
    else:
        evaluate(joint,root,output,np)


if __name__=="__main__":
    main()
