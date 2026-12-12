"""StatePlan parameter-level self-improvement experiments."""

from .curriculum import ZPDCurriculumController
from .engine import ExperimentConfig, run_arm, select_device, set_global_seed, train_seed_model
from .metrics import (compute_distinct_ngrams, compute_policy_kl_on_probe,
                      compute_unique_trace_ratio, evaluate_model_on_splits, rollout_episodes)
from .model import ModelConfig, RegVMTransformer, StatePlanTransformer
from .task import (BASE, NREGS, NUM_STATES, OPS, StatePlanProblem, apply_op_int,
                   build_benchmark_datasets, get_split_bucket, get_state_graph,
                   get_transition_table, int_to_state, parse_step_tokens, prune_loops,
                   sample_problems, state_to_int, verify_episode_exact, verify_episode_proxy_parity)
from .tokenizer import RegVMTokenizer, StatePlanTokenizer

__all__ = [
    "BASE", "NREGS", "NUM_STATES", "OPS", "ExperimentConfig", "ModelConfig", "RegVMTokenizer",
    "RegVMTransformer", "StatePlanProblem", "StatePlanTokenizer", "StatePlanTransformer",
    "ZPDCurriculumController", "apply_op_int", "build_benchmark_datasets", "compute_distinct_ngrams",
    "compute_policy_kl_on_probe", "compute_unique_trace_ratio", "evaluate_model_on_splits",
    "get_split_bucket", "get_state_graph", "get_transition_table", "int_to_state",
    "parse_step_tokens", "prune_loops", "rollout_episodes", "run_arm", "sample_problems",
    "select_device", "set_global_seed", "state_to_int", "train_seed_model", "verify_episode_exact",
    "verify_episode_proxy_parity",
]
