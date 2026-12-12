"""Validate local ogbn-arxiv v1 and record a summary without exporting data rows."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor  # loads the OpenMP runtime
from cpu_runtime import cpu_ids, thread_pools


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_dataset(base, reference_hashes):
    if len(reference_hashes) != 13:
        raise ValueError(f"Expected 13 official reference files, found {len(reference_hashes)}")
    comparisons = {
        path: sha256(base / path) == expected_hash
        for path, expected_hash in reference_hashes.items()
    }

    def numeric(path):
        return pd.read_csv(base / path, header=None).to_numpy()

    tables = {
        "features": numeric("raw/node-feat.csv.gz").astype(np.float32),
        "labels": numeric("raw/node-label.csv.gz"),
        "years": numeric("raw/node_year.csv.gz"),
        "edges": numeric("raw/edge.csv.gz"),
    }
    expected_shapes = {
        "features": (169343, 128), "labels": (169343, 1),
        "years": (169343, 1), "edges": (1166243, 2),
    }
    table_stats = {
        name: {"shape": list(values.shape), "missing": int(np.isnan(values).sum()),
               "infinite": int(np.isinf(values).sum())}
        for name, values in tables.items()
    }
    n_nodes = len(tables["features"])
    n_edges = len(tables["edges"])
    years = tables["years"].ravel()
    labels = tables["labels"].ravel()
    node_mapping = pd.read_csv(base / "mapping/nodeidx2paperid.csv.gz")
    label_mapping = pd.read_csv(base / "mapping/labelidx2arxivcategeory.csv.gz")
    checks = {
        "all_reference_hashes_match": all(comparisons.values()),
        "dimensions": all(tables[name].shape == shape for name, shape in expected_shapes.items()),
        "finite_and_nonmissing": all(np.isfinite(values).all() for values in tables.values()),
        "declared_node_count": numeric("raw/num-node-list.csv.gz").tolist() == [[n_nodes]],
        "declared_edge_count": numeric("raw/num-edge-list.csv.gz").tolist() == [[n_edges]],
        "feature_label_year_row_counts_agree": len(labels) == len(years) == n_nodes,
        "node_mapping_complete_in_row_order": np.array_equal(node_mapping["node idx"], np.arange(n_nodes)),
        "paper_ids_complete_and_unique": node_mapping["paper id"].notna().all() and node_mapping["paper id"].is_unique,
        "label_mapping_complete_in_row_order": np.array_equal(label_mapping["label idx"], np.arange(40)),
        "category_names_complete_and_unique": label_mapping["arxiv category"].notna().all() and label_mapping["arxiv category"].is_unique,
        "label_values_match_mapping": np.array_equal(np.unique(labels), np.arange(40)),
        "year_values_are_integers": years.dtype.kind in "iu",
        "edge_ids_in_range": tables["edges"].dtype.kind in "iu" and ((tables["edges"] >= 0) & (tables["edges"] < n_nodes)).all(),
    }

    splits = {name: numeric(f"split/time/{name}.csv.gz").ravel() for name in ("train", "valid", "test")}
    combined = np.concatenate(list(splits.values()))
    checks["official_splits_partition_nodes"] = combined.dtype.kind in "iu" and np.array_equal(
        np.sort(combined), np.arange(n_nodes)
    )
    split_stats = {}
    if checks["official_splits_partition_nodes"] and checks["feature_label_year_row_counts_agree"]:
        for name, indices in splits.items():
            split_years = years[indices]
            split_stats[name] = {"nodes": len(indices), "min_year": int(split_years.min()),
                                 "max_year": int(split_years.max())}
        checks["official_year_cutoffs"] = (
            split_stats["train"]["max_year"] <= 2017
            and split_stats["valid"]["min_year"] == split_stats["valid"]["max_year"] == 2018
            and split_stats["test"]["min_year"] >= 2019
        )
    return {
        "checks": {name: bool(passed) for name, passed in checks.items()},
        "comparison_sha256_equal": comparisons,
        "tables": table_stats,
        "classes": int(len(np.unique(labels))),
        "years": {"min": int(years.min()), "max": int(years.max())},
        "mapping_rows": {"paper": len(node_mapping), "category": len(label_mapping)},
        "official_time_split": split_stats,
    }


def host_info():
    if os.name == "nt":
        command = (
            "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
            "$hostInfo = Get-CimInstance -ClassName Win32_ComputerSystem; "
            "$osInfo = Get-CimInstance -ClassName Win32_OperatingSystem; "
            "$processors = Get-CimInstance -ClassName Win32_Processor; "
            "[ordered]@{os = $osInfo.Caption; kernel = $osInfo.Version; "
            "cpu_model = (($processors.Name | Sort-Object -Unique) -join '; '); "
            "memory_kib = [long]($hostInfo.TotalPhysicalMemory / 1024)} | ConvertTo-Json -Compress"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            check=True, capture_output=True, encoding="utf-8",
        )
        return json.loads(result.stdout)

    mem_total = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal:"))
    cpu_model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name"))
    os_name = next(line.split("=", 1)[1].strip('"') for line in Path("/etc/os-release").read_text().splitlines()
                   if line.startswith("PRETTY_NAME="))
    return {"os": os_name, "kernel": platform.release(), "cpu_model": cpu_model,
            "memory_kib": int(mem_total.split()[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/arxiv"))
    parser.add_argument("--manifest", type=Path, default=Path("logs/ogbn_arxiv_v1_manifest.json"))
    default_log = "logs/windows_setup.json" if os.name == "nt" else "logs/phase_00_setup.json"
    parser.add_argument("--output", type=Path, default=Path(default_log))
    args = parser.parse_args()

    pools = thread_pools()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    dataset = check_dataset(args.data_dir, manifest["file_sha256"])
    setup = {
        "dataset": dataset,
        "reference_manifest": str(args.manifest),
        "archive_sha256_from_manifest": manifest["archive_sha256"],
        "teacher_source_sha256": json.loads(Path("configs/teacher_mlp.json").read_text(encoding="utf-8"))["teacher_source_sha256"],
        **host_info(),
        "visible_logical_cpus": len(cpu_ids()),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "numpy", "scipy", "pandas", "scikit-learn", "joblib", "networkx", "threadpoolctl", "matplotlib"
        )},
        "thread_pools": pools,
        "openblas_loaded": any(pool["internal_api"] == "openblas" for pool in pools),
        "hgb_supports_n_jobs": "n_jobs" in HistGradientBoostingRegressor().get_params(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(setup, ensure_ascii=False, indent=2)
    args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    if not setup["openblas_loaded"] or not all(dataset["checks"].values()):
        raise SystemExit("Phase 0 validation failed")


if __name__ == "__main__":
    main()
