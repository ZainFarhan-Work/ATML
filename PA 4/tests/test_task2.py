"""Task 2 unit tests (CPU).  python -m unittest tests.test_task2 -v"""
import unittest
import torch
from task2_attention.part_a_operators.ops import dense_attention, tiled_attention
from task2_attention.part_b_mqar import attn as A
from task2_attention.part_c_kv import cache_ops as C


class T(unittest.TestCase):
    def test_tiled_equals_dense_and_sdpa(self):
        q, k, v = [torch.randn(2, 3, 200, 32, dtype=torch.float64) for _ in range(3)]
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        self.assertLess((dense_attention(q, k, v) - ref).abs().max().item(), 1e-5)
        for bq, bk in ((32, 32), (64, 128), (200, 7)):
            self.assertLess((tiled_attention(q, k, v, bq, bk) - ref).abs().max().item(), 1e-5)

    def test_causality_and_allmasked(self):
        q, k, v = [torch.randn(1, 2, 64, 16) for _ in range(3)]
        k2 = k.clone(); k2[:, :, 30:] += 5
        for f in (dense_attention, lambda a, b, c: tiled_attention(a, b, c, 16, 16)):
            self.assertEqual((f(q, k, v)[:, :, :30] - f(q, k2, v)[:, :, :30]).abs().max().item(), 0.0)
        m = torch.ones(64, 64, dtype=torch.bool); m[5:9] = False
        for f in (lambda a, b, c: dense_attention(a, b, c, mask=m), lambda a, b, c: tiled_attention(a, b, c, 16, 16, mask=m)):
            o = f(q, k, v); self.assertTrue(torch.isfinite(o).all()); self.assertTrue((o[:, :, 5:9] == 0).all())

    def test_linear_forms(self):
        q, k, v = [torch.randn(2, 4, 128, 32) for _ in range(3)]
        r = A.linear_recurrent(q, k, v)
        self.assertLess((A.linear_parallel(q, k, v) - r).abs().max().item(), 1e-5)
        self.assertLess((A.linear_chunked(q, k, v, 32) - r).abs().max().item(), 1e-5)

    def test_masks(self):
        w = A.causal_window_mask(256, 64, "cpu"); d = A.causal_dilated_mask(256, 64, 4, "cpu")
        self.assertEqual(int(w[255].sum()), 64); self.assertEqual(int(d[255].sum()), 64)
        self.assertEqual(d[255].nonzero().flatten().tolist()[-3:], [247, 251, 255])
        self.assertEqual(d[255].nonzero().flatten()[0].item(), 255 - 4 * 63)  # offsets 0,4,...,252
        q, k, v = [torch.randn(1, 4, 256, 32) for _ in range(3)]
        self.assertLess((A.local_banded(q, k, v, 64) - A.attend(q, k, v, "window")).abs().max().item(), 1e-5)

    def test_kv_bytes_and_packing(self):
        g = C.Geom.__new__(C.Geom); g.nl, g.hkv, g.dh = 28, 2, 128
        L = 2633
        self.assertEqual(C.mb(g, L, 4), 2 * 28 * 2 * 128 * ((L // 64) * (32 + 4) + 2 * (L % 64)))
        self.assertEqual(g.m16(L), 4 * 28 * 2 * 128 * L)
        budget = C.mb(g, L, 4)
        n = C.max_keep(g, budget, 2, L); self.assertLessEqual(C.evict_bytes(g, n, 2), budget); self.assertGreater(C.evict_bytes(g, n + 1, 2), budget)
        ne = C.choose_n_extra(g, L, budget, 72, 2, 2)
        by, det = C.hybrid_bytes(g, L, ne, 72, 2, 2); self.assertLessEqual(by, budget)
        self.assertEqual(det["n_fp"] + det["n_lp_quantized"], L)
        for bits in (2, 4):
            k = torch.randn(1, 2, 200, 128).half(); v = torch.randn(1, 2, 200, 128).half()
            for lay in ("token", "channel"):
                p = C.encode_kv(k, v, lay, bits); gg = C.Geom.__new__(C.Geom); gg.nl, gg.hkv, gg.dh = 1, 2, 128
                self.assertEqual(p["bytes"], C.mb(gg, 200, bits))
                kk, vv = C.decode_kv(p); kq, vq = C.fq_layout(k[:, :, :192], v[:, :, :192], lay, bits)
                self.assertTrue(torch.equal(kk[:, :, :192], kq) and torch.equal(vv[:, :, :192], vq))
                self.assertTrue(torch.equal(kk[:, :, 192:], k[:, :, 192:]))  # trailing tokens stay FP16


if __name__ == "__main__":
    unittest.main()
