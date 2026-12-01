"""Model adapters with ONE interface so the same speculative-sampling code runs on real LMs and on exact toy Markov chains.
    reset(ids)      : discard state, absorb `ids` (list[int]); no logits returned
    feed(ids)       : append tokens, return next-token logits [len(ids), V] (fp32) for the position after each fed token
    crop(n)         : keep only the first n absorbed tokens (rollback)
    n               : number of absorbed tokens (physical cache length)
"""
from __future__ import annotations
import torch
from transformers import DynamicCache


class HFAdapter:
    def __init__(self, model, device="cuda"):
        self.model, self.device = model, device
        self.cache, self.n = None, 0

    @torch.no_grad()
    def reset(self, ids):
        self.cache, self.n = DynamicCache(), 0
        if len(ids):
            x = torch.as_tensor(ids, dtype=torch.long, device=self.device)[None]
            self.model(input_ids=x, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
            self.n = x.shape[1]

    @torch.no_grad()
    def feed(self, ids):
        x = ids if torch.is_tensor(ids) else torch.as_tensor(ids, dtype=torch.long, device=self.device)
        x = x.reshape(1, -1).to(self.device)
        out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True)
        self.n += x.shape[1]
        return out.logits[0].float()

    def crop(self, n):
        """Truncate every layer's K/V to n tokens. Done by direct slicing so it does not depend on the transformers version's DynamicCache.crop() semantics."""
        if n < self.n:
            c = self.cache
            if hasattr(c, "layers"):
                for l in c.layers:
                    l.keys = l.keys[..., :n, :]; l.values = l.values[..., :n, :]
            else:
                c.key_cache = [k[..., :n, :] for k in c.key_cache]; c.value_cache = [v[..., :n, :] for v in c.value_cache]
        self.n = n


class ToyAdapter:
    """Order-1 Markov 'language model': next-token logits depend only on the last absorbed token. table[v] = logits after token v."""

    def __init__(self, table):
        self.table = table
        self.toks, self.n = [], 0

    def reset(self, ids):
        self.toks, self.n = list(ids), len(ids)

    def feed(self, ids):
        ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
        self.toks += ids; self.n = len(self.toks)
        return self.table[torch.tensor(ids)]

    def crop(self, n):
        self.toks = self.toks[:n]; self.n = n
