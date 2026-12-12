"""Deterministic integer allocations for the ZPD and learning-progress curriculum."""

import math


class ZPDCurriculumController:
    def __init__(self, lengths=(1, 2, 3, 4, 5, 6), ema_decay=0.8, lp_weight=1.0,
                 frontier_bonus=0.5, unlock_threshold=0.65, floor_weight=0.05):
        self.lengths = list(lengths)
        if not self.lengths or len(set(self.lengths)) != len(self.lengths):
            raise ValueError("lengths must be nonempty and distinct")
        if not 0 <= ema_decay < 1 or not 0 <= unlock_threshold <= 1:
            raise ValueError("invalid EMA decay or unlock threshold")
        if floor_weight <= 0 or min(lp_weight, frontier_bonus) < 0:
            raise ValueError("invalid curriculum weights")
        self.ema_decay = ema_decay
        self.lp_weight = lp_weight
        self.frontier_bonus = frontier_bonus
        self.unlock_threshold = unlock_threshold
        self.floor_weight = floor_weight
        self.p_ema = dict.fromkeys(self.lengths, 0.0)
        self.lp = self.p_ema.copy()

    def update(self, solve_rates):
        for length, rate in solve_rates.items():
            if length not in self.p_ema or not 0 <= rate <= 1:
                raise ValueError("invalid length or solve rate")
        for length in self.lengths:
            previous = self.p_ema[length]
            rate = solve_rates.get(length, previous)
            self.lp[length] = (1 - self.ema_decay) * (rate - previous)
            self.p_ema[length] = previous + self.lp[length]

    def _weights(self):
        weights = {}
        for length, p in self.p_ema.items():
            frontier = (length - 1 in self.p_ema and
                        self.p_ema[length - 1] >= self.unlock_threshold and p < 0.25)
            weights[length] = (4 * p * (1 - p) + self.lp_weight * max(self.lp[length], 0)
                               + self.frontier_bonus * frontier + self.floor_weight)
        return weights

    def allocate_counts(self, total_problems):
        if total_problems < 0:
            raise ValueError("total_problems must be nonnegative")
        weights = self._weights()
        total = sum(weights.values())
        quotas = {l: total_problems * w / total for l, w in weights.items()}
        counts = {l: math.floor(q) for l, q in quotas.items()}
        by_remainder = sorted(self.lengths, key=lambda l: quotas[l] - counts[l], reverse=True)
        for length in by_remainder[:total_problems - sum(counts.values())]:
            counts[length] += 1
        return counts

    def state_dict(self):
        return {"lengths": list(self.lengths), "ema_decay": self.ema_decay,
                "lp_weight": self.lp_weight, "frontier_bonus": self.frontier_bonus,
                "unlock_threshold": self.unlock_threshold, "floor_weight": self.floor_weight,
                "p_ema": self.p_ema.copy(), "lp": self.lp.copy(), "weights": self._weights()}
