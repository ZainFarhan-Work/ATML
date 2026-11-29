"""Unit tests for Task 1 building blocks (CPU, no model download).  python -m unittest tests.test_task1 -v"""
import unittest, copy
import numpy as np
import torch
from task1_compression.quantization.quantizer import quant_dequant, pack_bits, unpack_bits, packed_bytes, serialize_matrix
from task1_compression.pruning.prune import row_mask, nm_mask, per_row_counts, scores
from task1_compression.sensitivity import allocation as A


class T(unittest.TestCase):
    def test_pack_roundtrip_and_bytes(self):
        for b in (2, 3, 4, 8):
            W = torch.randn(16, 256)
            _, q, s, z = quant_dequant(W, b, 128, return_q=True)
            buf = pack_bits(q[0].numpy(), b)
            self.assertTrue((unpack_bits(buf, b, q.shape[1]) == q[0].numpy()).all())
            self.assertEqual(len(serialize_matrix(W, b)), packed_bytes(16, 256, b)["total"])

    def test_quant_properties(self):
        W = torch.randn(8, 384)
        for b in (8, 4, 3, 2):
            Wh = quant_dequant(W, b, 128)
            g = W.reshape(8, 3, 128); gh = Wh.reshape(8, 3, 128)
            step = ((g.amax(-1) - g.amin(-1)) / (2 ** b - 1))
            self.assertTrue(((gh - g).abs().amax(-1) <= step * 0.51 + 1e-3).all())
        e = [(quant_dequant(W, b) - W).pow(2).mean().item() for b in (2, 3, 4, 8)]
        self.assertTrue(all(x > y for x, y in zip(e, e[1:])))

    def test_masks(self):
        W = torch.randn(10, 64); sc = W.abs()
        m = row_mask(sc, 32); self.assertTrue((m.sum(1) == 32).all())
        k = per_row_counts(105, 10, "cpu"); self.assertEqual(int(k.sum()), 105)
        m = row_mask(sc, k); self.assertTrue((m.sum(1) == k).all())
        # pruned entries are exactly the smallest scores of each row
        for r in range(10):
            self.assertLessEqual(sc[r][m[r]].max(), sc[r][~m[r]].min())
        n = nm_mask(sc, 2, 4); self.assertTrue((n.reshape(10, 16, 4).sum(-1) == 2).all())
        norm = torch.rand(64) + 0.1
        self.assertFalse(torch.equal(row_mask(sc, 32), row_mask(scores(W, norm), 32)))

    def _units(self):
        shapes = [(256, 64), (64, 64), (64, 64), (64, 256), (256, 64), (64, 256)] * 5
        return [dict(name=f"u{i}", rows=r, din=d, n=r * d, block=i // 7, proj="x") for i, (r, d) in enumerate(shapes)]

    def test_sparsity_allocation_exact(self):
        units = self._units(); rng = np.random.default_rng(0)
        d = {u["name"]: float(np.exp(rng.normal())) for u in units}
        for s in (0.5, 0.75):
            for alpha in (0.0, 0.1, 0.5):
                z, T_ = A.allocate_sparsity(units, d, alpha, s)
                self.assertEqual(sum(z.values()), T_)
                for u in units:
                    self.assertTrue(0.10 * u["n"] - 1 <= z[u["name"]] <= 0.85 * u["n"] + 1)
        # more sensitive units are pruned less
        z, _ = A.allocate_sparsity(units, {u["name"]: (100.0 if i == 0 else 1.0) for i, u in enumerate(units)}, 0.1, 0.5)
        self.assertLess(z["u0"] / units[0]["n"], z["u1"] / units[1]["n"])

    def test_bit_allocation_budget(self):
        cfg = dict(quant=dict(group_size=64, scale_bytes=2, zero_bytes=1))
        units = self._units(); rng = np.random.default_rng(1)
        cost = {}
        for u in units:
            base = float(np.exp(rng.normal()))
            for b in (2, 3, 4, 8):
                cost[(u["name"], b)] = base * 4.0 ** (-b)
        uni = lambda b: sum(A.bytes_for_bits(u["rows"], u["din"], b, cfg) for u in units)
        for b in (3, 4):
            bits, used = A.allocate_bits(units, cost, cfg, uni(b), (2, 3, 4, 8))
            self.assertLessEqual(used, uni(b)); self.assertGreater(used, 0.9 * uni(b))
            tot = sum(A.bytes_for_bits(u["rows"], u["din"], bits[u["name"]], cfg) for u in units)
            self.assertEqual(tot, used)
            self.assertLessEqual(sum(cost[(n, bb)] for n, bb in bits.items()), sum(cost[(u["name"], b)] for u in units) + 1e-9)

    def test_awq_fold_equivalence_fp32(self):
        """Rescaling by s and folding 1/s into the previous op preserves the block output in full precision."""
        from transformers import Qwen2Config
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding
        cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1)
        cfg._attn_implementation = "sdpa"
        layer = Qwen2DecoderLayer(cfg, 0).float().eval()
        x = torch.randn(2, 16, 64); pos = torch.arange(16)[None]
        pe = Qwen2RotaryEmbedding(cfg)(x, pos)
        kw = dict(attention_mask=None, position_ids=pos, position_embeddings=pe)
        y0 = layer(x, **kw); y0 = y0[0] if isinstance(y0, tuple) else y0
        a, m = layer.self_attn, layer.mlp
        s1, s2, s3 = [torch.rand(64) + 0.5, torch.rand(64) + 0.5, torch.rand(128) + 0.5]
        with torch.no_grad():
            layer.input_layernorm.weight /= s1
            for l in (a.q_proj, a.k_proj, a.v_proj): l.weight *= s1[None]
            layer.post_attention_layernorm.weight /= s2
            for l in (m.gate_proj, m.up_proj): l.weight *= s2[None]
            m.up_proj.weight /= s3[:, None]; m.down_proj.weight *= s3[None]
        y1 = layer(x, **kw); y1 = y1[0] if isinstance(y1, tuple) else y1
        self.assertLess((y1 - y0).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
