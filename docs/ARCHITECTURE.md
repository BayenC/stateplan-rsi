# StatePlan-RSI: 最小参数级递归自我改进闭环系统架构规范

## 1. 研究目标与实验定位
本项目在本地 Apple Silicon（MPS）或 CPU 上构建一个可完全复现、零外部依赖的**最小参数级递归自我改进（Minimal Parameter-Level RSI）闭环系统**，基准环境为 **StatePlan（5 寄存器四进制符号状态规划虚拟机）**。

### 核心科学特性
1. **严格零长程人工标注（Strict Short-Horizon Cold Start）**：
   - 5 个四进制寄存器构成 $4^5 = 1024$ 个离散状态，6 种结构化耦合操作（`INC0`, `DEC0`, `ROL`, `ROR`, `ADD01`, `SWAP02`）形成直径 $\ge 8$ 的有向状态转移图（Directed State-Transition Graph），共包含超过 100 万对 `(s_init, s_goal)` 规划问题。
   - 精确结果验证器的随机猜测碰撞率仅为 $1/1024 \approx 0.098\%$。
   - **种子训练集（`seed_train`）严格仅包含最短路径距离 $d \in \{1, 2\}$ 的短规划样本，且保证其每一个中间子状态对 $(s_t, s_{\text{goal}})$ 均哈希落入 `train` 桶（步级零泄漏）**；对于 $d \in \{3, 4, 5, 6\}$ 及未见分布外长度 $d \in \{7, 8\}$，系统获得**零人工标注监督**。
2. **闭环 Markov 策略与世界模型忠实度显微镜**：
   - 每步输入恒定长度状态提示 `<BOS> r0 r1 r2 r3 r4 -> g0 g1 g2 g3 g4 =`（消除纯位置外推悬崖），自回归输出 `> OP : n0 n1 n2 n3 n4 <EOS>`（同步预测动作 `OP` 与内部世界模型转移状态 `n0..n4`）。
   - **仅结果形式验证器（Outcome-Only Verifier）**仅提取并执行动作序列 $[op_1, \dots, op_T]$ 检查最终状态 $s_T == s_{\text{goal}}$，不监督中间预测状态；离线评估则同步检验内部世界模型预测是否步步忠实（`trace_exact_match`、`step_accuracy`、`spurious_correct`）。
3. **四大参数级 RSI 核心机制**：
   - **ZPD + 学习进度自主课程控制器（`ZPDCurriculumController`）**：追踪各深度 $d \in \{1..6\}$ 的 EMA 求解率与学习进度，将探索预算动态聚焦到求解率接近 0.5 的前沿深度。
   - **无神諭环路裁剪 + 按剩余步数分层的持久化验证档案库（Loop-Pruned Remaining-Distance Stratified Archive）**：对验证成功的轨迹自动裁剪重访状态的无效环路（不依赖最短路神谕），按剩余步数 $\text{rem\_d} = L - t$ 去重入库并优先强化新涌现的前沿深度（$\text{rem\_d} \ge 3$）。
   - **Token 级 Clipped GRPO + Schulman-k3 Reverse-KL 锚定**：基于组内相对优势（含效率偏好项）同时强化成功路径、抑制失败/冗余路径，并以无偏 k3 KL 散度锚定当前已接受检查点防止策略坍塌。
   - **经验验证准入门控（Empirical Validation Acceptance Gate）**：仅在独立验证集 `val_gate` 满足非退化与防遗忘底线时提交新权重，否则回滚参数并自适应提高探索温度、衰减学习率（同时保留已通过形式验证的档案库知识）。
4. **五组严格受控实验臂**（共享比特级一致的 $\theta_0$，每代严格匹配梯度更新步数 `grad_steps_per_gen`，跨 3 随机种子 `42, 123, 2026`）：
   - `seed_only_sft`：等算力静态监督控制基线（仅在 `d <= 2` 种子集上继续 SFT）。
   - `unverified_self_train`：无验证器自我训练（复现 **Model Collapse / 模型坍塌**）。
   - `uniform_star`：精确验证器 + 均匀深度采样 + 无分层 FIFO 验证缓冲 + 纯 SFT（公平 ReST^EM / STaR 基线）。
   - `rsi_zpd_grpo`：完整最小 RSI 闭环系统。
   - `noisy_verifier_rsi`：与 `rsi_zpd_grpo` 机制完全一致，但验证器与门控指标均替换为粗糙 1-bit 奇偶代理验证器（`sum(s_T) % 2 == sum(s_goal) % 2`，50% 假阳性率），用于复现 **Goodhart 定律 / Proxy Reward Hacking**。

## 2. 模块接口契约 (`src/rsi_loop/`)

### 2.1 `src/rsi_loop/tokenizer.py`
固定 17 词表 `StatePlanTokenizer`（并导出别名 `RegVMTokenizer = StatePlanTokenizer`）：
- `0: "<PAD>"`, `1: "<BOS>"`, `2: "<EOS>"`
- `3: "->"`, `4: "="`, `5: ">"`, `6: ":"`
- `7..10: "0"`, `"1"`, `"2"`, `"3"`
- `11..16: "INC0"`, `"DEC0"`, `"ROL"`, `"ROR"`, `"ADD01"`, `"SWAP02"`
- 属性：`pad_id=0, bos_id=1, eos_id=2, arrow_id=3, eq_id=4, step_id=5, colon_id=6, vocab_size=17`
- 方法：`encode(tokens)`, `decode(ids, skip_special=False)`, `format_prompt(s_cur, s_goal)`, `format_step(op, s_next)`

### 2.2 `src/rsi_loop/task.py`
- 常量：`NREGS = 5`, `BASE = 4`, `NUM_STATES = 1024`, `OPS = ("INC0", "DEC0", "ROL", "ROR", "ADD01", "SWAP02")`
- 状态编解码与确定性转移：`int_to_state(x)`, `state_to_int(st)`, `apply_op_int(x, op)`, `get_transition_table()`
- 哈希分桶与步级零泄漏划分：`get_split_bucket(s0, sg) -> "train" | "val" | "test"`（`sha256(f"{s0}:{sg}")[:8] % 100`: `0..69 train`, `70..84 val`, `85..99 test`）
- 预计算图缓存 `get_state_graph()`（缓存 `by_dist[1..8]["train"|"val"|"test"]` 与仅含步级零泄漏的 `seed_plans` for `d <= 2`）
- `StatePlanProblem` dataclass：`s0: int`, `sg: int`, `distance: int`, `canonical_key: str`
- `sample_problems(n, distance, split, rng, unique=True) -> list[StatePlanProblem]`
- `build_benchmark_datasets(seed, seed_d1=2500, seed_d2=4000, val_per_dist=100, test_per_dist=120) -> dict`:
  - `seed_train`: list of `{"problem": StatePlanProblem, "ops": list[str], "step_examples": list[tuple[list[int], list[int]]]}`（严格仅含 `d in (1, 2)` 且每一步后缀均在 `train` 桶！）
  - `val_gate`: dict `{d: list[StatePlanProblem]}` for `d in 1..6`（严格来自 `val` 桶）
  - `heldout_test`: dict `{d: list[StatePlanProblem]}` for `d in 1..8`（严格来自 `test` 桶，其中 `7, 8` 为未见 OOD 深度！）
- 解析、环路裁剪与验证：
  - `parse_step_tokens(tokens) -> tuple[str | None, int | None]`
  - `prune_loops(state_history: list[int], traj_steps: list) -> list`
  - `verify_episode_exact(final_state: int, goal_state: int) -> float`
  - `verify_episode_proxy_parity(final_state: int, goal_state: int) -> float`

### 2.3 `src/rsi_loop/model.py`
保留已通过 Apple M5 MPS 数值一致性验证（误差 `< 1e-6`）的 `RegVMTransformer`（并导出别名 `StatePlanTransformer = RegVMTransformer`），`ModelConfig` 默认 `vocab_size=17, d_model=192, n_layers=4, n_heads=6, d_ff=512, max_seq_len=64, rope_theta=10000.0, pad_id=0`。

### 2.4 `src/rsi_loop/curriculum.py`
保留 `ZPDCurriculumController`（`lengths=(1, 2, 3, 4, 5, 6)`）。

### 2.5 `src/rsi_loop/metrics.py`
- `compute_distinct_ngrams(sequences, n=2)`、`compute_unique_trace_ratio(sequences)`、`compute_policy_kl_on_probe(model, ref_model, probe_batch, device)`
- `rollout_episodes(model, tokenizer, problems, max_steps, device, temperature=0.0, top_p=1.0, generator=None, batch_size=512) -> list[dict]`：
  - 执行闭环多步 rollout，返回每条轨迹的 `exact`, `proxy`, `trace_exact`, `step_accuracy`, `spurious_correct`, `format_valid`, `traj` (list of `(prompt_ids, comp_ids)`), `clean_traj` (环路裁剪后), `mean_entropy`, `steps`, `clean_steps`, `action_seq`。
- `evaluate_model_on_splits(model, tokenizer, dataset_by_dist, device, batch_size=512, extra_steps=2)`：
  - 在每个深度 `d` 上执行贪心闭环 rollout（`max_steps = d + extra_steps`），返回 `per_length[d]` 及聚合指标：
    `macro_exact_L1_6`, `hard_exact_L3_6`, `seed_exact_L1_2`, `ood_exact_L7_8`, `macro_proxy_L1_6`, `macro_trace_exact_L1_6`, `macro_step_acc_L1_6`, `macro_spurious_L1_6`, `mean_entropy_L1_6`, `distinct_2gram_L1_6`, `unique_trace_ratio_L1_6`, `format_valid_L1_6`, `mean_steps_L1_6`。

### 2.6 `src/rsi_loop/engine.py`
- `ExperimentConfig` dataclass（默认全量参数：`generations=18, seed_steps=1400, grad_steps_per_gen=65, batch_size=128, rollout_batch_size=512, eval_batch_size=512, problems_per_gen=420, group_size=8, seed_lr=1.2e-3, lr=4.5e-4, temperature=1.0, top_p=0.95, clip_eps=0.2, grpo_weight=0.20, kl_beta=0.04, replay_weight=1.0, archive_per_rem_cap=6000, frontier_seed_fraction=0.20, extra_steps=2, gate_tolerance=0.015, gate_max_seed_regression=0.08, exploration_factor=1.12, rollback_lr_factor=0.75, log_test_every_gen=True`）
- `train_seed_model(cfg, tokenizer, datasets, device)`：严格仅在 `seed_train`（`d <= 2`）上训练 $\theta_0$（`weight_decay=0.01`）。
- `run_arm(arm_name, cfg, base_state_dict, tokenizer, datasets, device)`：
  - 支持全部 5 条实验臂：`seed_only_sft`, `unverified_self_train`, `uniform_star`, `rsi_zpd_grpo`, `noisy_verifier_rsi`。
  - 匹配每代梯度步数 `grad_steps_per_gen`。
  - `uniform_star` 使用公平 FIFO 验证缓冲（以种子初始化，容量 20000，无 ZPD、无环路裁剪、无分层、无 GRPO、无 KL、无门控）。
  - `rsi_zpd_grpo` 与 `noisy_verifier_rsi` 使用：ZPD+LP 课程 -> `group_size` 路闭环 rollout -> 结果验证（`rsi_zpd_grpo` 使用精确终点+效率偏好与环路裁剪；`noisy_verifier_rsi` 使用 1-bit 奇偶代理）-> 按剩余步数分层的持久化去重档案库（`rem_d >= 3` 前沿优先）-> Token-level Clipped GRPO + Schulman-k3 Reverse-KL + 档案库巩固 -> 经验验证准入门控（不接受时回滚权重与优化器状态并调节温度/学习率，保留已验证档案知识）。
  - 每代落盘完整 JSONL（含 `accepted_val`, `accepted_test`, `seed_probe_kl`, `candidate_probe_kl`, `curriculum`, `archive_by_rem`, `solve_rates`, `rollout_entropy`, `rollout_distinct_2gram`, `rollout_unique_trace_ratio`）与结束汇总 `_summary.json`（含 `initial_val`, `final_val`, `initial_test`, `heldout_test`）。
