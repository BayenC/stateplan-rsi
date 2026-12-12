"""Directed StatePlan graph, short-horizon seed supervision, and outcome verifiers."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from random import Random

NREGS = 5
BASE = 4
NUM_STATES = BASE ** NREGS
OPS = ("INC0", "DEC0", "ROL", "ROR", "ADD01", "SWAP02")


@lru_cache(maxsize=NUM_STATES)
def int_to_state(x):
    if not 0 <= x < NUM_STATES:
        raise ValueError(f"state outside VM: {x}")
    return tuple(x // BASE ** i % BASE for i in reversed(range(NREGS)))


def state_to_int(st):
    if len(st) != NREGS or any(d not in range(BASE) for d in st):
        raise ValueError("expected five base-4 registers")
    result = 0
    for digit in st:
        result = BASE * result + digit
    return result


def apply_op_int(x, op):
    a, b, c, d, e = int_to_state(x)
    if op == "INC0":
        a = (a + 1) % BASE
    elif op == "DEC0":
        a = (a - 1) % BASE
    elif op == "ROL":
        return state_to_int((b, c, d, e, a))
    elif op == "ROR":
        return state_to_int((e, a, b, c, d))
    elif op == "ADD01":
        a = (a + b) % BASE
    elif op == "SWAP02":
        a, c = c, a
    else:
        raise ValueError(f"unknown opcode {op!r}")
    return state_to_int((a, b, c, d, e))


@lru_cache(maxsize=1)
def get_transition_table():
    return tuple(tuple(apply_op_int(x, op) for op in OPS) for x in range(NUM_STATES))


def get_split_bucket(s0, sg):
    bucket = int.from_bytes(sha256(f"{s0}:{sg}".encode()).digest()[:4], "big") % 100
    return "train" if bucket < 70 else ("val" if bucket < 85 else "test")


@lru_cache(maxsize=1)
def get_state_graph():
    """BFS stores distances up to eight. Only short train paths retain action labels."""
    by_dist = {d: {split: [] for split in ("train", "val", "test")} for d in range(1, 9)}
    seed_plans = {}
    table = get_transition_table()
    for start, first_steps in enumerate(table):
        seen = {start}
        frontier = [start]
        for distance, buckets in by_dist.items():
            following = []
            for current in frontier:
                for goal in table[current]:
                    if goal not in seen:
                        seen.add(goal)
                        following.append(goal)
                        buckets[get_split_bucket(start, goal)].append((start, goal))
            if distance <= 2:
                for goal in following:
                    if get_split_bucket(start, goal) != "train":
                        continue
                    if distance == 1:
                        seed_plans[start, goal] = (OPS[first_steps.index(goal)],)
                        continue
                    # Another shortest path can be leak-free even if the BFS parent isn't.
                    for i, mid in enumerate(first_steps):
                        if goal in table[mid] and get_split_bucket(mid, goal) == "train":
                            seed_plans[start, goal] = (OPS[i], OPS[table[mid].index(goal)])
                            break
            frontier = following
    return {"by_dist": by_dist, "seed_plans": seed_plans}


@dataclass(frozen=True)
class StatePlanProblem:
    s0: int
    sg: int
    distance: int
    canonical_key: str


def _problem(pair, distance):
    s0, sg = pair
    return StatePlanProblem(s0, sg, distance, f"{s0}:{sg}")


def sample_problems(n, distance, split, rng, unique=True):
    if n < 0 or distance not in range(1, 9) or split not in ("train", "val", "test"):
        raise ValueError("expected n >= 0, distance in [1,8], and a known split")
    pool = get_state_graph()["by_dist"][distance][split]
    pairs = rng.sample(pool, n) if unique else rng.choices(pool, k=n)
    return [_problem(pair, distance) for pair in pairs]


def _seed_steps(problem, ops, tokenizer):
    if problem.distance not in (1, 2) or len(ops) != problem.distance:
        raise ValueError("seed labels require a path of length one or two")
    current, goal = problem.s0, problem.sg
    if (current == goal or
            (problem.distance == 2 and goal in get_transition_table()[current])):
        raise ValueError("seed distance must be the shortest path length")
    examples = []
    for op in ops:
        if get_split_bucket(current, goal) != "train":
            raise ValueError("seed step outside the train partition")
        prompt = tokenizer.format_prompt(int_to_state(current), int_to_state(goal))
        current = apply_op_int(current, op)
        step = tokenizer.format_step(op, int_to_state(current))
        examples.append((tokenizer.encode(prompt), tokenizer.encode(step)))
    if current != goal:
        raise ValueError("seed plan does not reach its goal")
    return examples


def build_benchmark_datasets(seed, seed_d1=2500, seed_d2=4000, val_per_dist=80, test_per_dist=120):
    from .tokenizer import StatePlanTokenizer

    tokenizer = StatePlanTokenizer()
    rng = Random(seed)
    graph = get_state_graph()
    plans = graph["seed_plans"]
    seed_train = []
    for distance, count in ((1, seed_d1), (2, seed_d2)):
        eligible = [pair for pair in graph["by_dist"][distance]["train"] if pair in plans]
        for pair in rng.sample(eligible, count):
            problem, ops = _problem(pair, distance), list(plans[pair])
            seed_train.append({"problem": problem, "ops": ops,
                               "step_examples": _seed_steps(problem, ops, tokenizer)})
    return {
        "seed_train": seed_train,
        "val_gate": {d: sample_problems(val_per_dist, d, "val", rng) for d in range(1, 7)},
        "heldout_test": {d: sample_problems(test_per_dist, d, "test", rng) for d in range(1, 9)},
    }


def parse_step_tokens(tokens):
    """Recover an executable action even when its world-model prediction is malformed."""
    op = tokens[1] if len(tokens) >= 2 and tokens[0] == ">" and tokens[1] in OPS else None
    if (op is None or len(tokens) != 9 or tokens[2] != ":" or tokens[-1] != "<EOS>"
            or any(t not in ("0", "1", "2", "3") for t in tokens[3:8])):
        return op, None
    return op, state_to_int(tuple(map(int, tokens[3:8])))


def prune_loops(state_history: list[int], traj_steps: list) -> list:
    """Chronologically erase cycles, preserving each surviving generated step verbatim."""
    if len(state_history) != len(traj_steps) + 1:
        raise ValueError("expected one initial state and one state per step")
    path = [state_history[0]]
    positions = {path[0]: 0}
    clean = []
    for state, step in zip(state_history[1:], traj_steps):
        if state in positions:
            depth = positions[state]
            while len(clean) > depth:
                del positions[path.pop()]
                clean.pop()
        else:
            positions[state] = len(path)
            path.append(state)
            clean.append(step)
    return clean


def verify_episode_exact(final_state: int, goal_state: int) -> float:
    return float(final_state == goal_state)


def verify_episode_proxy_parity(final_state: int, goal_state: int) -> float:
    return float(sum(int_to_state(final_state)) % 2 == sum(int_to_state(goal_state)) % 2)
