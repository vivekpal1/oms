"""Run the v1 training handoff and paired Solana Bench pilot."""

import argparse
import gzip
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from probe import main as probe

REPO = Path(__file__).resolve().parents[2]
BASE = "thinkingmachines/Inkling-2-Mini"
FREE = f"{BASE}:peft:65536:free"
TRAIN = "r0_action_sft_train.jsonl.gz"
VALIDATION = "r0_action_sft_validation.jsonl.gz"
REDTEAM = "r0_redteam_security_eval.jsonl.gz"
CELLS = ["oms3-tinker:base", "oms3-tinker:tuned"]


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def redteam(data):
    cases = rows(data / REDTEAM)
    if len(cases) != 48 or len({case["id"] for case in cases}) != 48:
        raise ValueError("Expected 48 unique held-out references")
    return {
        "rows": len(cases),
        "scored": 0,
        "status": "blocked",
        "reason": "The archive has no executable prompts, fixtures or grading criteria.",
        "unscored_ids": [case["id"] for case in cases],
    }


def train(stage, data, out):
    import numpy as np
    import tinker
    from tinker_cookbook.checkpoint_utils import save_checkpoint
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    smoke = stage == "smoke"
    train_rows, val_rows = rows(data / TRAIN), rows(data / VALIDATION)
    rng = random.Random(0)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    if smoke:
        train_rows, val_rows = train_rows[:16], val_rows[:4]
    else:
        val_rows = val_rows[:32]
    size = 8 if smoke else 128
    steps = (len(train_rows) + size - 1) // size
    out.mkdir(parents=True, exist_ok=False)
    model = FREE if smoke else BASE
    service = tinker.ServiceClient(display_name=f"r0-mini-v1-{stage}")
    client = service.create_lora_training_client(base_model=model, rank=32, seed=0).result()
    renderer = get_renderer("tml_v0", get_tokenizer(model))

    def datums(batch, reduction="mean"):
        return [
            conversation_to_datum(row["messages"], renderer, 32768, TrainOnWhat.LAST_ASSISTANT_MESSAGE,
                                  reduction=reduction)
            for row in batch
        ]

    def measure(result, batch):
        logprobs = np.concatenate([item["logprobs"].tolist() for item in result.loss_fn_outputs])
        weights = np.concatenate([datum.loss_fn_inputs["weights"].tolist() for datum in batch])
        if weights.sum() <= 0:
            raise ValueError("No supervised tokens in batch")
        return float(-np.dot(logprobs, weights) / weights.sum())

    validation = datums(val_rows, reduction="none")
    with (out / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
        def log(record):
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            metrics.write(line + "\n")
            metrics.flush()

        def validate():
            result = client.forward(validation, loss_fn="cross_entropy").result()
            return measure(result, validation)

        log({"step": 0, "model": model, "validation_nll": validate(),
             "validation_rows": len(validation),
             "validation_tokens": sum(d.model_input.length for d in validation)})
        for step, offset in enumerate(range(0, len(train_rows), size), start=1):
            batch = datums(train_rows[offset:offset + size])
            lr = 0.00054 * (1 - (step - 1) / steps)
            backward = client.forward_backward(batch, loss_fn="cross_entropy").result()
            client.optim_step(tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)).result()
            record = {"step": step, "train_nll": measure(backward, batch), "learning_rate": lr,
                      "train_rows": len(batch), "train_tokens": sum(d.model_input.length for d in batch)}
            if step == steps or step % 25 == 0:
                record.update(validation_nll=validate(),
                              validation_tokens=sum(d.model_input.length for d in validation))
            log(record)
            if not smoke and step % 25 == 0 and step != steps:
                save_checkpoint(client, name=f"{step:06}", log_path=str(out), kind="state",
                                loop_state={"step": step}, ttl_seconds=604800)

    paths = save_checkpoint(client, name="final", log_path=str(out), kind="both",
                            loop_state={"step": steps})
    receipt = {"model": model, "steps": steps, "epochs": 1, **paths}
    (out / "final.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "train", "bench", "redteam"])
    parser.add_argument("--data", type=Path, required=True, help="Verified, unpacked v1 archive")
    parser.add_argument("--out", type=Path, required=True, help="Shared output directory for all stages")
    parser.add_argument("--variant", choices=["basic", "swap"], default="basic")
    parser.add_argument("--runs", type=int, default=1, help="Number of interleaved pairs per variant")
    parser.add_argument("--dry-run", action="store_true", help="Validate the plan without Tinker or Docker")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    out = args.out.resolve()
    stage = args.stage
    if stage == "redteam":
        report = redteam(args.data)
        if not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            (out / "redteam.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "unscored_ids"}))
        return 0 if args.dry_run else 2
    if stage == "bench":
        cmd = ["node", "bench/src/run.ts", *[arg for cell in CELLS for arg in ("--cell", cell)],
               "--variant", args.variant, "--runs", str(args.runs), "--out-root", str(out / "bench")]
        if args.dry_run:
            subprocess.run([*cmd, "--dry-run"], cwd=REPO, check=True)
            return 0
        checkpoint = json.loads((out / "train" / "final.json").read_text(encoding="utf-8"))
        if checkpoint["model"] != BASE or checkpoint["epochs"] != 1:
            parser.error("Expected a final checkpoint from the one-epoch paid pilot")
        if probe() != 0:
            return 1
        env = {**os.environ, "OMS_TINKER_PYTHON": sys.executable,
               "OMS_TINKER_CHECKPOINT": checkpoint["sampler_path"]}
        subprocess.run(cmd, cwd=REPO, env=env, check=True)
        subprocess.run(["node", "bench/src/run.ts", "report", "--out-root", str(out / "bench"),
                        *[arg for cell in CELLS for arg in ("--cell", cell)]], cwd=REPO, check=True)
        return 0

    if args.dry_run:
        count = {}
        for split, filename in (("train", TRAIN), ("validation", VALIDATION)):
            data_rows = rows(args.data / filename)
            if not data_rows or any(row["messages"][-1]["role"] != "assistant" for row in data_rows):
                parser.error(f"Invalid {split} conversations")
            count[split] = len(data_rows)
        print(json.dumps({"stage": stage, "model": FREE if stage == "smoke" else BASE, "epochs": 1,
                          "steps": 2 if stage == "smoke" else (count["train"] + 127) // 128, **count}))
        return 0
    if stage == "train" and not (out / "smoke" / "final.json").is_file():
        parser.error("Complete the free smoke test in this --out directory first")
    if probe() != 0:
        return 1
    train(stage, args.data, out / stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
