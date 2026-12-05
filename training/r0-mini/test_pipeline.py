import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import pipeline
import probe
import sample


class PipelineTest(unittest.TestCase):
    def test_probe_requires_200(self):
        with patch.dict("os.environ", {"TINKER_API_KEY": "test-key"}), patch.object(probe, "build_opener") as build:
            opener = build.return_value
            opener.open.return_value.__enter__.return_value.status = 200
            self.assertEqual(probe.main(), 0)
            for status in (402, 403):
                opener.open.side_effect = HTTPError(probe.URL, status, "", {}, None)
                self.assertEqual(probe.main(), 1)

    def test_redteam_is_unscorable_not_zero_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            with gzip.open(data / pipeline.REDTEAM, "wt") as stream:
                for row in range(48):
                    stream.write(json.dumps({"id": str(row)}) + "\n")
            result = pipeline.redteam(data)
            self.assertEqual((result["status"], result["rows"], result["scored"]), ("blocked", 48, 0))

    def test_smoke_and_one_epoch_checkpoint_with_fake_tinker(self):
        import tinker
        from tinker_cookbook import checkpoint_utils

        rows = [{"messages": [{"role": "user", "content": "What is Solana?"},
                              {"role": "assistant", "content": "A blockchain."}]}]
        for stage, train_count, steps, model in (("smoke", 20, 2, pipeline.FREE), ("train", 131, 2, pipeline.BASE)):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                client = Mock()

                def forward(batch, **_):
                    data = [{"logprobs": Mock(tolist=Mock(return_value=[-2] * d.model_input.length))}
                            for d in batch]
                    return Mock(result=Mock(return_value=SimpleNamespace(loss_fn_outputs=data)))

                client.forward.side_effect = forward
                client.forward_backward.side_effect = forward
                service = Mock()
                service.create_lora_training_client.return_value.result.return_value = client
                output = Path(directory) / stage
                paths = {"state_path": "tinker://mock/weights/final",
                         "sampler_path": "tinker://mock/sampler_weights/final"}
                with (
                    patch.object(tinker, "ServiceClient", return_value=service),
                    patch.object(pipeline, "rows", side_effect=[rows * train_count, rows * 4]),
                    patch.object(checkpoint_utils, "save_checkpoint", return_value=paths),
                ):
                    pipeline.train(stage, Path(directory), output)
                self.assertEqual(client.optim_step.call_count, steps)
                self.assertEqual(service.create_lora_training_client.call_args.kwargs["base_model"], model)
                metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
                self.assertAlmostEqual(metrics[0]["validation_nll"], 2)
                self.assertAlmostEqual(metrics[-1]["validation_nll"], 2)
                self.assertEqual(sum(record.get("train_rows", 0) for record in metrics),
                                 16 if stage == "smoke" else train_count)
                self.assertEqual(json.loads((output / "final.json").read_text())["sampler_path"], paths["sampler_path"])

    def test_sampler_routes_base_and_checkpoint_with_real_renderer(self):
        import tinker

        tool = {"name": "read", "description": "Read a file", "parameters": {"type": "object"}}
        request = {"base": pipeline.BASE, "maxInput": 32768, "maxTokens": 16, "messages": [
            {"role": "system", "content": "Read files if needed."},
            {"role": "tool_declare", "content": json.dumps([{"type": "function", "function": tool}])},
            {"role": "user", "content": "Read GOAL.md"},
            {"role": "assistant", "content": [], "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}},
            ]},
            {"role": "tool", "name": "read", "tool_call_id": "call_1", "content": "goal"},
        ]}
        service = Mock()
        client = service.create_sampling_client.return_value.result.return_value
        client.sample.return_value.result.return_value = SimpleNamespace(
            sequences=[SimpleNamespace(tokens=[], stop_reason="length")])
        with patch.object(tinker, "ServiceClient", return_value=service):
            for target in ({"base_model": pipeline.BASE}, {"model_path": "tinker://mock/sampler_weights/final"}):
                result = sample.sample({**request, "checkpoint": target.get("model_path")})
                self.assertEqual(result["stopReason"], "length")
                self.assertGreater(result["input"], 0)
                service.create_sampling_client.assert_called_with(**target)


if __name__ == "__main__":
    unittest.main()
