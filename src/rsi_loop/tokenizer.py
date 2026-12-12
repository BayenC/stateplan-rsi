"""StatePlan's fixed step-level wire format."""

from .task import OPS, int_to_state


def _digits(state):
    return map(str, int_to_state(state) if isinstance(state, int) else state)


class StatePlanTokenizer:
    tokens = ("<PAD>", "<BOS>", "<EOS>", "->", "=", ">", ":",
              "0", "1", "2", "3", *OPS)
    pad_id, bos_id, eos_id, arrow_id, eq_id, step_id, colon_id = range(7)
    vocab_size = len(tokens)
    _ids = dict(zip(tokens, range(vocab_size)))

    def encode(self, tokens):
        return [self._ids[token] for token in tokens]

    def decode(self, ids, skip_special=False):
        result = []
        for index in ids:
            index = int(index)
            if not 0 <= index < self.vocab_size:
                raise ValueError(f"unknown token ID {index}")
            if not skip_special or index > self.eos_id:
                result.append(self.tokens[index])
        return result

    def format_prompt(self, s_cur, s_goal):
        return ["<BOS>", *_digits(s_cur), "->", *_digits(s_goal), "="]

    def format_step(self, op, s_next):
        return [">", op, ":", *_digits(s_next), "<EOS>"]


RegVMTokenizer = StatePlanTokenizer
