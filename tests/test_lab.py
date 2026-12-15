import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import lab  # noqa: E402
from bench import kv_sweep  # noqa: E402


class LabCliTests(unittest.TestCase):
    def test_validate_quant_type(self):
        self.assertEqual(lab.validate_quant_type("q4_k_m"), "Q4_K_M")
        with self.assertRaises(Exception):
            lab.validate_quant_type("NOT_A_TYPE")

    def test_fa_state(self):
        self.assertTrue(kv_sweep.fa_state("llama_context: flash_attn = enabled"))
        self.assertFalse(kv_sweep.fa_state("flash_attn = disabled"))
        self.assertIsNone(kv_sweep.fa_state("no attention information"))

    def test_cell_completed_requires_explicit_fa(self):
        rows = [{
            "variant": "f16", "kv_type_v": "q8_0", "prompt_len": 512,
            "status": "ok", "ppl": None,
            "cmd": "llama-bench -ctv q8_0 -fa on",
            "notes": "explicit -fa on; flash_attention_active=True",
        }]
        with mock.patch.object(kv_sweep.common, "read_jsonl", return_value=rows):
            self.assertTrue(kv_sweep.cell_completed("f16", "q8_0", 512, "decode", "results/raw/kv.jsonl"))

        rows[0] = dict(rows[0], cmd="llama-bench -ctv q8_0 -fa auto", notes="flash_attention_active=None")
        with mock.patch.object(kv_sweep.common, "read_jsonl", return_value=rows):
            self.assertFalse(kv_sweep.cell_completed("f16", "q8_0", 512, "decode", "results/raw/kv.jsonl"))

    def test_cell_completed_treats_broken_ppl_as_settled(self):
        rows = [{
            "variant": "f16", "kv_type_v": "q4_0", "prompt_len": 4096,
            "status": "failed", "ppl": 1751.0,
            "cmd": "llama-perplexity -ctv q4_0 -fa on",
            "notes": "implausible KV PPL (>100): quantized V numerically broken",
        }]
        with mock.patch.object(kv_sweep.common, "read_jsonl", return_value=rows):
            self.assertTrue(kv_sweep.cell_completed("f16", "q4_0", 4096, "ppl", "results/raw/kv.jsonl"))
            self.assertIsNone(kv_sweep.latest_kv_row("f16", "q4_0", 4096, "decode", "results/raw/kv.jsonl"))

    def test_doctor_structure(self):
        cfg = common.load_config()
        report = lab.collect_doctor(cfg)
        self.assertIn("bench", report["binaries"])
        self.assertIn("chosen_threads", report)
        # Models are gitignored downloads; a fresh clone has none to validate.
        if report["models_valid"] > 0:
            self.assertGreaterEqual(report["models_valid"], 1)

    def test_inspect_existing_model(self):
        cfg = common.load_config()
        model = common.resolve(common.variant(cfg, "q4_k_m")["path"])
        if not model.exists():
            self.skipTest("Q4_K_M GGUF not present")
        meta = lab.inspect_model(model, cfg)
        self.assertGreater(meta["n_params"], 0)
        self.assertGreater(meta["bits_per_weight"], 0)


if __name__ == "__main__":
    unittest.main()
