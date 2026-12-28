import gzip
import json
import tempfile
import unittest
from pathlib import Path

import fireworks_glm53 as fw


class FireworksGLM53Test(unittest.TestCase):
    def test_convert_row_moves_tool_declare_to_top_level_tools(self):
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
        row = {
            "id": "r0-test-1",
            "messages": [
                {"role": "system", "content": "You are r0-mini."},
                {"role": "tool_declare", "content": json.dumps(tools)},
                {"role": "user", "content": "Read lib.rs"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "function": {"name": "read", "arguments": {"path": "lib.rs"}}}
                ]},
            ],
        }
        conv = fw.convert_row(row)
        self.assertEqual(conv["tools"], tools)
        self.assertEqual([m["role"] for m in conv["messages"]], ["system", "user", "assistant"])

    def test_convert_row_rejects_non_assistant_final_message(self):
        with self.assertRaises(ValueError):
            fw.convert_row({"messages": [{"role": "user", "content": "hi"}]})

    def test_convert_dataset_writes_stratified_val_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            out = Path(tmp) / "out"
            data.mkdir()
            tool_row = {
                "messages": [
                    {"role": "user", "content": "check"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": {}}}]},
                ]
            }
            text_row = {
                "messages": [
                    {"role": "user", "content": "explain"},
                    {"role": "assistant", "content": "Solana uses Sealevel."},
                ]
            }
            with gzip.open(data / fw.TRAIN_GZ, "wt", encoding="utf-8") as f:
                for _ in range(4):
                    f.write(json.dumps(tool_row) + "\n")
            with gzip.open(data / fw.VAL_GZ, "wt", encoding="utf-8") as f:
                for _ in range(6):
                    f.write(json.dumps(tool_row) + "\n")
                for _ in range(6):
                    f.write(json.dumps(text_row) + "\n")

            summary = fw.convert_dataset(data, out, val_eval_rows=4, seed=0)
            self.assertEqual(summary["train_rows"], 4)
            self.assertEqual(summary["val_rows"], 12)
            self.assertEqual(summary["val_eval_rows"], 4)
            eval_rows = [json.loads(l) for l in Path(summary["val_eval_path"]).read_text().splitlines()]
            self.assertEqual(sum(bool(r["messages"][-1].get("tool_calls")) for r in eval_rows), 2)

    def test_paid_tier_requires_explicit_allow_paid(self):
        with self.assertRaises(SystemExit):
            fw.main(["train", "--data", "/tmp/x", "--out", "/tmp/y", "--training-tier", "paid", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
