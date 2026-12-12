# Arxiv-CPU-Benchmark

CPU-efficient machine learning on ogbn-arxiv: benchmarking, long-tailed classification, model optimization, and performance analysis.

天津大学数据挖掘课程复现实验。数据源是 Open Graph Benchmark 的 [ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv)，采用 128 维节点特征和 40 个类别。

教师提供的原始 benchmark.py 属于课程材料，由原课程提交单独留存。此仓库提供按其模型、随机种子、划分和执行顺序编写的 scripts/benchmark_baseline.py，以及从课程源代码核对的 MLP 参数和教师文件 SHA-256。发布版将本机历史依赖移到精简的汇总存档中，使用相对路径和独立输出目录。模型训练、类别权重、折划分和分数偏移算法沿用原实验。

## 环境与数据

在 Windows 原生 PowerShell 中从克隆后的项目根目录运行。需要 Conda、Python 3.9.23 和 OpenBLAS。选定调优和两次天研对照核验逻辑核 0–3 与两个四线程上限。

~~~powershell
conda env create --file environment.yml
conda activate tj-arxiv-cpu
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
~~~

若本地已有官方数据，把官方解压目录放在 data/arxiv 下即可。首次准备数据可运行以下命令，核验下载包后解压。本步骤需要网络，实验本身使用本地数据。

~~~powershell
if (-not (Test-Path -LiteralPath 'data/arxiv')) {
    New-Item -ItemType Directory -Path data -Force | Out-Null
    curl.exe --fail --location --retry 3 --output data/arxiv.zip https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip
    if ($LASTEXITCODE -ne 0) { throw 'OGB download failed' }
    $manifest = Get-Content -Raw logs/ogbn_arxiv_v1_manifest.json | ConvertFrom-Json
    $actual = (Get-FileHash -LiteralPath data/arxiv.zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $manifest.archive_sha256) { throw 'Unexpected OGB archive SHA-256' }
    python -m zipfile -e data/arxiv.zip data
    if ($LASTEXITCODE -ne 0) { throw 'OGB extraction failed' }
}
python -B scripts/check_setup.py --output runs/dataset_check.json
python -B scripts/phase_02_protocol.py
~~~

划分程序用种子 42 还原教师的 50K 抽样、35K/15K 分层划分及原 28K/7K 开发划分，对照已有哈希后在本地生成 data/local/phase_02_indices.npz。协议、各组类别和有序索引哈希在 configs/evaluation_protocol.json 及 results/class_groups.csv 中。课程抽样协议独立于 OGB 的官方时间划分。

## 复现入口

| 实验 | 入口 | 复跑输出 |
|---|---|---|
| 教师基线 | scripts/benchmark_baseline.py | runs/baseline |
| 加权 RBF-SVC 的 28K 三折权重网格 | scripts/svc_weight_grid.py | runs/weight_grid |
| 天研建议的 28K 前后对照 | scripts/tianyan_svc_score_offset.py | runs/tianyan_28k |
| 冻结的 35K 训练、15K 最终验收 | scripts/tianyan_svc_final_15k.py | runs/tianyan_15k |

基线复跑包含课程脚本的 15K 基线评价。仅查看已有结果时直接使用下方存档。明确需要复现时运行对应命令，并使用独立输出目录。

~~~powershell
python -B -u scripts/benchmark_baseline.py --data-dir data/arxiv --log runs/baseline/benchmark.log --results runs/baseline/baseline_results.csv
python -B -u scripts/svc_weight_grid.py --out runs/weight_grid
python -B -u scripts/tianyan_svc_score_offset.py --out runs/tianyan_28k
~~~

加权网格固定 gamma=0.0078125，并按归档配置复用 7 个已有组合，补跑 11 个组合。每折用训练数据拟合标准化器及样本均值归一化的类别权重。28K 天研对照固定 alpha=0.5、C=2，只依照训练类别频率求出分数偏移，比较同一 OvR 分数上的 rho=0 与 rho=1。原生 predict 单列，最高票并列带来的差异单独核验。

最终验收已完成，发布整理只复制并校验存档。以下入口用于在独立输出目录明确复现这次冻结协议。第一条命令先锁定配置和有序索引哈希，第二条各拟合一次教师 MLP 和加权 SVC，并共享一次 OvR 分数调用。15K 曾用于教师基线评价，后续模型选择使用开发划分，最终结果只有一次冻结验收。

~~~powershell
python -B -u scripts/tianyan_svc_final_15k.py --out runs/tianyan_15k --freeze
if ($LASTEXITCODE -eq 0) {
    python -B -u scripts/tianyan_svc_final_15k.py --out runs/tianyan_15k
}
~~~

## 已核对的结果

- [课程基线汇总](results/reference/baseline_results.csv)来自最初的 WSL 环境。后续调优和最终验收来自 Windows 原生 CPU 环境，各自保留计时口径。
- [18 组权重网格](results/reference/svc_weight_grid.csv)及[逐折汇总](results/reference/svc_weight_grid_folds.csv)记录 28K 折外结果。校准所用的 alpha=0.5、C=2 是冻结的 Accuracy 与 Macro-F1 折中配置。
- [天研建议 28K 对照](results/reference/tianyan_svc_score_offset.csv)中，固定偏移使三折均值 Macro-F1 提高 0.00400、尾类宏召回提高 1.30 个百分点，Accuracy 下降 0.0036 个百分点。
- [15K 最终验收](results/reference/tianyan_svc_final_15k.csv)中，rho=1 相较 rho=0 多判对 6 条尾类样本，尾类宏召回提高 1.37 个百分点。Macro-F1 变化为 −0.000030，三折观察到的 Macro-F1 提升在这次验收中未重现。原生 SVC 的指标和同平台教师 MLP 均单列。
- [原最终协议](configs/final_15k_reference.json)、[28K 核验摘要](results/reference/tianyan_28k_verification.json)和[15K 核验摘要](results/reference/tianyan_15k_verification.json)保留原冻结参数、验证结论及汇总 CSV 哈希。结果存档与复跑产物分开。

本仓库收录代码、配置、不可逆哈希与汇总结果。原始特征、样本、划分索引和模型都在本地重建。
