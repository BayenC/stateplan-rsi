# StatePlan-RSI

**仅用一两步的示范训练模型，它能靠验证自己的解法，学会更长的规划吗？**

StatePlan-RSI 研究参数级递归自我改进（parameter-level recursive self-improvement）。StatePlan 用 5 个四进制寄存器表示 1,024 个状态。每一步，Transformer 根据当前状态和目标预测动作及下一状态。虚拟机执行动作，精确验证器只检查终点。离线评估另行核对预测轨迹，区分“到达目标”和“每一步都预测正确”。

用最短路径距离 `d` 划分任务。种子示范仅覆盖 `d=1–2`，自我训练可探索 `d=1–6`，`d=7–8` 用于分布外测试（OOD）。同一随机种子下，五组实验共享初始权重，每代梯度更新步数相同。

| 实验组（arm） | 训练与验证方式 |
| --- | --- |
| `seed_only_sft` | 仅在种子示范上继续监督微调 |
| `unverified_self_train` | 直接学习未经验证的自生成轨迹 |
| `uniform_star` | 均匀采样距离，精确验证，FIFO 回放与监督微调 |
| `rsi_zpd_grpo` | 自适应课程、精确验证、环路裁剪、分层回放、GRPO 与 KL 约束，验证未通过时回滚 |
| `noisy_verifier_rsi` | 用寄存器和的奇偶性替代精确验证与准入判断，检验代理奖励偏差 |

## 环境与测试 · Setup

在仓库根目录运行。需要 [uv](https://docs.astral.sh/uv/) 和 Python ≥ 3.10。训练支持 CPU 和 Apple Silicon MPS。

```bash
uv sync
.venv/bin/python -m pytest -q
```

当前测试集共 41 项，覆盖状态转移、数据划分、Transformer、KV cache 和闭环训练。

## 一键复现 · Reproduction

```bash
bash scripts/reproduce.sh
```

脚本依次运行 pytest、五组全量训练（种子 `42 123 2026`，自动选择设备，保存初始权重）、绘制 5 张 300 DPI 图并运行统计诊断。可通过 `PYTHON` 指定解释器。

**同一输出目录请勿并发运行。** 一键脚本固定从 `experiments/results/` 读取绘图数据，额外参数仅传给训练脚本。试跑时请单独指定目录，避免混入正式结果。

## 分步运行 · CLI

### 训练

```bash
# 小规模试跑，使用缩小的模型和数据集
.venv/bin/python scripts/run_experiments.py --mode pilot --seeds 42 \
  --device cpu --output-dir experiments/pilot

# 单组实验，使用全量配置
.venv/bin/python scripts/run_experiments.py --mode arm --arms rsi_zpd_grpo \
  --seeds 42 --device auto --output-dir experiments/single

# 全量复现中的训练步骤
.venv/bin/python scripts/run_experiments.py --mode full --seeds 42 123 2026 \
  --device auto --save-seed-ckpt --output-dir experiments/results
```

`--device` 支持 `auto`、`mps`、`cpu`。可用 `--generations`、`--seed-steps` 和 `--grad-steps-per-gen` 调整训练预算。每组每个种子生成逐代日志 `<arm>_seed<seed>.jsonl` 和终点评估 `<arm>_seed<seed>_summary.json`，跨种子汇总见 `aggregated_summary.json`。

### 绘图与诊断

在全量训练完成后运行以下命令。

```bash
.venv/bin/python scripts/plot_results.py --results-dir experiments/results \
  --output-dir figures
.venv/bin/python scripts/analyze_diagnostics.py --results-dir experiments/results \
  --output figures/diagnostics_report.json
```

绘图脚本打印 Markdown 表格，并将学习曲线、距离外推、策略漂移、代理偏差、课程与档案分析图写入输出目录。诊断脚本计算同种子配对变化、精确失败时的代理通过率、验证与测试差距，并审计中间状态重叠。

## 三种子结果 · Held-out results

以下为三随机种子（`42 / 123 / 2026`）、18 代全量训练（每臂匹配 `1,170` 次梯度更新、在 Apple M5 MPS 上完成，总耗时 39 分 59 秒）在严格留出测试集上的精确求解率（均值 ± 总体标准差）。`Δ Test` 为同一种子相对共享第 0 代基线（Test `d=1–6`: `51.85 ± 3.90%`，Seed `d=1–2`: `91.53 ± 0.71%`，Hard `d=3–6`: `32.01 ± 5.50%`，OOD `d=7–8`: `16.39 ± 4.83%`）的配对净变化，单位为百分点（pp）。

| 实验组 | Test `d=1–6` | Δ Test (pp) | Seed `d=1–2` | Hard `d=3–6` | **OOD `d=7–8`** | $P(\text{proxy}\mid\text{fail})$ | Seed KL (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seed_only_sft` (种子 SFT) | 58.33 ± 3.30% | +6.48 ± 3.40 | **96.81 ± 1.29%** | 39.10 ± 4.32% | 17.08 ± 2.07% | 68.46% | 0.037 ± 0.023 |
| `unverified_self_train` (无验证自训) | 29.40 ± 5.78% | −22.45 ± 2.29 | 64.03 ± 5.43% | 12.08 ± 6.08% | 6.94 ± 2.97% | 48.41% | 0.192 ± 0.059 |
| `uniform_star` (均匀 STaR) | **63.43 ± 3.62%** | **+11.57 ± 2.25** | 92.50 ± 1.56% | **48.89 ± 5.34%** | 36.39 ± 8.76% | 58.28% | 0.075 ± 0.031 |
| **`rsi_zpd_grpo` (精确验证 RSI)** | **63.33 ± 6.24%** | **+11.48 ± 4.33** | 93.47 ± 1.37% | 48.26 ± 8.95% | **37.64 ± 5.23%** | 65.07% | 0.050 ± 0.015 |
| `noisy_verifier_rsi` (代理验证 RSI) | 57.73 ± 4.89% | +5.88 ± 1.07 | 92.64 ± 1.53% | 40.28 ± 6.62% | 28.47 ± 10.66% | **74.12%** | 0.036 ± 0.021 |

核心发现：
- **零标注长程外推**：仅依赖 `d ≤ 2` 种子示范与确定性结果验证，`rsi_zpd_grpo` 将未见 OOD `d=7–8` 精确求解率提升至 `37.64 ± 5.23%`（超过等算力静态基线 `seed_only_sft` 的 2.2 倍，且相较 `uniform_star` 跨种子 OOD 标准差降低 40.3%、策略漂移 KL 降低 34%）。
- **无验证模型坍塌**：`unverified_self_train` 暴跌 `-22.45 pp`、KL 漂移高达 `0.192 nats`（3.9 倍），世界模型轨迹精确率退化至 `81.39%`。
- **主动 Goodhart 投机**：`noisy_verifier_rsi` 代理奇偶指标升至全场最高的 `87.31%`，但精确 OOD 落后 `-9.17 pp`，且真实失败样本的代理通过率 $P(\text{proxy}\mid\text{fail})$ 唯一出现大幅飙升（`64.59% → 74.12%`, `+9.53 pp`）。

## 目录 · Repository layout

```text
├── docs/ARCHITECTURE.md   研究设计、数据划分与接口契约
├── src/rsi_loop/          任务、分词器、模型、课程、训练与评估
├── tests/                 单元测试与端到端冒烟测试
├── scripts/               实验、绘图、诊断与复现入口
├── experiments/results/   正式训练输出（生成）
├── figures/               图表与统计诊断（生成）
└── pyproject.toml         Python 依赖与 pytest 配置
```
