"""Reconstruct the teacher split and freeze Phase 2 evaluation indices."""
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from benchmark_baseline import digest

DATA = Path("data/arxiv")
RESULTS = Path("results")
PROTOCOL = Path("configs/evaluation_protocol.json")
INDEX = Path("data/local/phase_02_indices.npz")
CLASSES = np.arange(40)
SEED = 42
GROUPS = ("Head", "Medium", "Tail")
PHASE1_LOG = Path("logs/benchmark.log")


def raw(name):
    return pd.read_csv(DATA / "raw" / f"{name}.csv.gz", header=None).to_numpy()


def class_counts(labels):
    return np.bincount(labels, minlength=len(CLASSES))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    with np.load(protocol["local_index_archive"], allow_pickle=False) as local:
        splits = {name: local[name] for name in local.files}
    for name in ("train", "valid", "test"):
        splits[f"official_{name}"] = pd.read_csv(DATA / "split/time" / f"{name}.csv.gz",
                                                header=None).to_numpy().ravel()
    if {name: digest(ids) for name, ids in splits.items()} != protocol["sha256"]:
        raise ValueError("Protocol and local index hashes differ")
    return splits


def groups_table(labels, splits):
    categories = pd.read_csv(DATA / "mapping/labelidx2arxivcategeory.csv.gz").set_index("label idx")["arxiv category"]
    rows = []
    for protocol, training in (("random_50k", "train_28k"), ("official_time", "official_train")):
        count = class_counts(labels[splits[training]])
        order = np.lexsort((CLASSES, -count))
        group_labels = np.repeat(GROUPS, [10, 20, 10])
        for rank, (category, group) in enumerate(zip(order, group_labels), 1):
            rows.append({"protocol": protocol, "training_split": training, "rank": rank,
                         "class_id": category, "category": categories.loc[category],
                         "training_count": count[category], "group": group})
    return pd.DataFrame(rows)


def assert_matches_frozen(path, matches):
    if path.exists() and not matches:
        raise ValueError(f"Existing frozen protocol artifact differs: {path}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    labels = raw("node-label").ravel().astype(int)
    rng = np.random.RandomState(SEED)
    sample = rng.choice(len(labels), 50000, replace=False)
    local_train, local_test = train_test_split(np.arange(len(sample)), test_size=.3,
                                              stratify=labels[sample], random_state=SEED)
    teacher_train, teacher_test = sample[local_train], sample[local_test]
    graph_sample = rng.choice(len(labels), 30000, replace=False)
    old_log = PHASE1_LOG.read_text(encoding="utf-8")
    old_sample_line = next(line for line in old_log.splitlines() if " INFO SPLIT subset " in line)
    old_graph_line = next(line for line in old_log.splitlines() if " INFO SPLIT Louvain " in line)
    expected = dict(re.findall(r"(sample|train|test)=([a-f0-9]{64})", old_sample_line))
    if expected != {"sample": digest(sample), "train": digest(teacher_train), "test": digest(teacher_test)}:
        raise ValueError("50K sample or teacher train/test hashes do not match Phase 1")
    if f"sample={digest(graph_sample)}" not in old_graph_line:
        raise ValueError("30K graph sample hash does not match Phase 1")

    training_counts = class_counts(labels[teacher_train])
    if len(training_counts) != len(CLASSES) or training_counts.min() < 2:
        raise ValueError("At least one teacher training class cannot support stratification")
    train, valid = train_test_split(teacher_train, train_size=28000, test_size=7000,
                                    stratify=labels[teacher_train], random_state=SEED)
    local = {"sample_50k": sample, "teacher_train_35k": teacher_train, "teacher_test_15k": teacher_test,
             "train_28k": train, "valid_7k": valid, "teacher_graph_sample_30k": graph_sample}
    official = {
        f"official_{name}": pd.read_csv(DATA / "split/time" / f"{name}.csv.gz", header=None).to_numpy().ravel()
        for name in ("train", "valid", "test")
    }
    if not np.array_equal(np.sort(np.concatenate([train, valid, teacher_test])), np.sort(sample)):
        raise ValueError("New split is not a disjoint partition of teacher sample")
    if not np.array_equal(np.sort(np.concatenate([train, valid])), np.sort(teacher_train)):
        raise ValueError("New train/validation are not a disjoint partition of teacher training")
    if not np.array_equal(np.sort(np.concatenate(list(official.values()))), np.arange(len(labels))):
        raise ValueError("Official time splits do not partition the full dataset")
    coverage = {}
    for name, ids in {**local, **official}.items():
        if len(np.unique(ids)) != len(ids) or (ids.min() < 0 or ids.max() >= len(labels)):
            raise ValueError(f"{name} contains duplicate or invalid IDs")
        count = class_counts(labels[ids])
        coverage[name] = {"n": len(ids), "classes_present": int(np.count_nonzero(count)),
                          "min_class_count": int(count.min())}
        if name in ("train_28k", "valid_7k", "teacher_test_15k") and not count.all():
            raise ValueError(f"Split {name} lost class coverage; no training scheduled")
    protocol = {
        "seed": SEED, "classes": len(CLASSES), "local_index_archive": INDEX.as_posix(),
        "official_time_split_source": "data/arxiv/split/time",
        "phase1_hash_reference": PHASE1_LOG.as_posix(),
        "hash_encoding": "SHA-256 of ordered little-endian signed int64 node IDs",
        "index_space": "zero-based row in original OGB node tables",
        "random_50k": {
            "sample": "sample_50k", "fit": "train_28k", "selection": "valid_7k", "test": "teacher_test_15k",
            "split": "train_test_split(ordered teacher train IDs, train_size=28000, test_size=7000, stratify=labels, random_state=42)",
            "test_status": "Previously scored by Phase 1; no model evaluation or selection on it in Phase 2",
        },
        "official_time": {
            "fit": "official_train", "selection": "official_valid", "test": "official_test",
            "phase2_role": "Descriptive only; separate subsequent temporal generalization protocol",
        },
        "group_file": (RESULTS / "class_groups.csv").as_posix(),
        "group_rule": "Compute counts on each protocol's training set only; sort by count descending, class ID ascending; Head 10 / Medium 20 / Tail 10; frozen",
        "preprocessing_fit_rule": "Fit learned preprocessing only on corresponding outer training data",
        "selection_rule": "Choose parameters on validation only; prior exposure to the original teacher test is recorded",
        "sha256": {name: digest(ids) for name, ids in {**local, **official}.items()},
        "coverage": coverage,
    }
    frozen_groups = groups_table(labels, {**local, **official})
    group_path = RESULTS / "class_groups.csv"
    assert_matches_frozen(PROTOCOL, not PROTOCOL.exists() or json.loads(PROTOCOL.read_text(encoding="utf-8")) == protocol)
    assert_matches_frozen(group_path, not group_path.exists() or pd.read_csv(group_path).equals(frozen_groups))
    if INDEX.exists():
        with np.load(INDEX, allow_pickle=False) as existing:
            assert_matches_frozen(INDEX, {name: digest(existing[name]) for name in existing.files} ==
                                  {name: digest(values) for name, values in local.items()})
    else:
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(INDEX, **local)
    if not PROTOCOL.exists():
        write_json(PROTOCOL, protocol)
    if not group_path.exists():
        frozen_groups.to_csv(group_path, index=False)
    logging.info("Teacher sample, 35K, 15K and 30K graph hashes match Phase 1. Class coverage and split hashes: %s",
                 json.dumps({"coverage": coverage, "sha256": protocol["sha256"]}))


if __name__ == "__main__":
    main()
