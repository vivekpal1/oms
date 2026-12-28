#!/usr/bin/env python3
"""Convert r0-mini-sft-v1 and run free-tier Fireworks Serverless LoRA SFT on GLM 5.3 Flash."""

from __future__ import annotations

import argparse
import functools
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

BASE_MODEL = "accounts/fireworks/models/glm-5p3-flash"
TOKENIZER_MODEL = "zai-org/GLM-5.3-Flash"
RENDERER_NAME = "glm53_flash"
TRAIN_GZ = "r0_action_sft_train.jsonl.gz"
VAL_GZ = "r0_action_sft_validation.jsonl.gz"


def load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def convert_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a Tinker Cookbook row (with optional tool_declare) to Fireworks chat JSONL."""
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Row missing non-empty messages list")
    if messages[-1].get("role") != "assistant":
        raise ValueError("Final message must have role 'assistant'")

    tools: list[dict[str, Any]] | None = None
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "tool_declare":
            parsed = json.loads(msg.get("content", ""))
            if not isinstance(parsed, list) or not all(isinstance(t.get("function"), dict) for t in parsed):
                raise ValueError("Malformed tool_declare payload")
            tools = parsed
        else:
            cleaned.append(dict(msg))

    out: dict[str, Any] = {"messages": cleaned}
    if tools is not None:
        out["tools"] = tools
    return out


def convert_dataset(
    data_dir: Path,
    out_dir: Path,
    *,
    val_eval_rows: int = 32,
    seed: int = 0,
    validate_renderer: bool = False,
    max_seq_len: int = 16384,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_raw = load_jsonl_gz(data_dir / TRAIN_GZ)
    val_raw = load_jsonl_gz(data_dir / VAL_GZ)

    train_conv = [convert_row(r) for r in train_raw]
    val_conv = [convert_row(r) for r in val_raw]

    train_out = out_dir / "r0_glm53_train.jsonl"
    val_out = out_dir / "r0_glm53_val.jsonl"
    val_eval_out = out_dir / f"r0_glm53_val{val_eval_rows}.jsonl"

    train_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_conv) + "\n", encoding="utf-8")
    val_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_conv) + "\n", encoding="utf-8")

    rng = random.Random(seed)
    tool_rows = [r for r in val_conv if r["messages"][-1].get("tool_calls")]
    text_rows = [r for r in val_conv if not r["messages"][-1].get("tool_calls")]
    rng.shuffle(tool_rows)
    rng.shuffle(text_rows)
    half = val_eval_rows // 2
    val_eval = tool_rows[:half] + text_rows[: val_eval_rows - half]
    val_eval_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_eval) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "train_rows": len(train_conv),
        "val_rows": len(val_conv),
        "val_eval_rows": len(val_eval),
        "train_path": str(train_out),
        "val_path": str(val_out),
        "val_eval_path": str(val_eval_out),
    }

    if validate_renderer:
        from transformers import AutoTokenizer
        from training.renderer import get_renderer
        from training.utils import render_messages_to_datums

        tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
        renderer = get_renderer(RENDERER_NAME, tok)
        for split_name, rows in (("train", train_conv), ("val", val_conv)):
            seq_lens: list[int] = []
            target_tokens = 0
            zero_target = 0
            for idx, r in enumerate(rows):
                datums = render_messages_to_datums(
                    r["messages"],
                    renderer=renderer,
                    train_on_what="last_assistant_message",
                    max_seq_len=max_seq_len,
                    tools=r.get("tools"),
                )
                for d in datums:
                    seq_lens.append(len(d.token_ids))
                    tlen = sum(1 for w in d.token_weights if w > 0)
                    target_tokens += tlen
                    if tlen == 0:
                        zero_target += 1
            if zero_target:
                raise ValueError(f"{split_name}: {zero_target} rows had zero target tokens")
            seq_lens.sort()
            summary[f"{split_name}_tokens"] = {
                "min": seq_lens[0],
                "p50": seq_lens[len(seq_lens) // 2],
                "p95": seq_lens[int(len(seq_lens) * 0.95)],
                "max": seq_lens[-1],
                "total_input": sum(seq_lens),
                "total_target": target_tokens,
            }

    return summary


class LocalSFTRuntime:
    """Caller-owned Fireworks runtime that keeps the session alive for free in-session rollouts."""

    def __init__(self, service: Any, checkpoint_client: Any) -> None:
        self.service = service
        self.checkpoint_client = checkpoint_client
        self.saved_checkpoints: list[str] = []

    def check_active(self) -> None:
        return None

    def checkpoint_saved(self, reference: str, cursor_path: Path) -> None:
        self.saved_checkpoints.append(reference)


def run_in_session_rollouts(
    service: Any,
    checkpoint_client: Any,
    val_path: Path,
    log_path: Path,
    *,
    num_prompts: int = 8,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Run free in-session rollouts strictly against this run's saved sampler checkpoint."""
    from fireworks.training.sdk import ModelInput, SamplingParams
    from transformers import AutoTokenizer
    from training.renderer import get_renderer
    from training.utils import progress as progress_utils
    from training.utils.supervised import build_tool_prefixed_messages

    session_name = service.training_session_name
    rows = checkpoint_client.list_training_session_checkpoints(session_name)
    promotable = sorted((r for r in rows if r.get("promotable")), key=lambda r: r.get("createTime", ""))
    if not promotable:
        return {"error": "no promotable sampler checkpoint found", "checkpoints": rows}
    target = promotable[-1]

    sampler_path = None
    prog_file = log_path / progress_utils.PROGRESS_FILE
    if prog_file.exists():
        for line in prog_file.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            for key in ("sampler_path", "path", "model_path", "checkpoint_path"):
                val = ev.get(key)
                if isinstance(val, str) and ("sampler" in val or "checkpoints" in val or "fireworks://" in val):
                    sampler_path = val
    if not sampler_path:
        sampler_path = target.get("checkpointPath") or target.get("name")

    tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    renderer = get_renderer(RENDERER_NAME, tok)
    stop_seqs = renderer.get_stop_sequences()

    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tool_rows = [r for r in val_rows if r["messages"][-1].get("tool_calls")]
    text_rows = [r for r in val_rows if not r["messages"][-1].get("tool_calls")]
    selected = tool_rows[: num_prompts // 2] + text_rows[: num_prompts - num_prompts // 2]

    sampler = service.create_sampling_client(model_path=sampler_path, tokenizer=tok)
    results = []
    tool_matches = 0
    tool_total = 0
    try:
        for idx, row in enumerate(selected):
            msgs = row["messages"][:-1]
            expected_msg = row["messages"][-1]
            prefixed = build_tool_prefixed_messages(msgs, renderer=renderer, tools=row.get("tools"))
            prompt_input = renderer.build_generation_prompt(prefixed)
            if not isinstance(prompt_input, ModelInput):
                prompt_input = ModelInput.from_ints(list(prompt_input))
            t0 = time.monotonic()
            resp = sampler.sample(
                prompt=prompt_input,
                num_samples=1,
                sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=stop_seqs),
            ).result()
            dt = time.monotonic() - t0
            seq = resp.sequences[0]
            decoded = tok.decode(seq.tokens, skip_special_tokens=False)
            exp_tools = [tc["function"]["name"] for tc in (expected_msg.get("tool_calls") or [])]
            matched = None
            if exp_tools:
                tool_total += 1
                matched = any(f"<tool_call>{name}" in decoded or name in decoded for name in exp_tools)
                if matched:
                    tool_matches += 1
            results.append(
                {
                    "idx": idx,
                    "has_tools": bool(row.get("tools")),
                    "expected_tools": exp_tools,
                    "expected_content_preview": str(expected_msg.get("content", ""))[:200],
                    "generated_tokens": len(seq.tokens),
                    "latency_s": round(dt, 2),
                    "tool_name_matched": matched,
                    "generated_preview": decoded[:400],
                }
            )
    finally:
        sampler.close()

    out = {
        "sampler_checkpoint": sampler_path,
        "checkpoint_record": target,
        "num_prompts": len(selected),
        "tool_total": tool_total,
        "tool_name_matches": tool_matches,
        "results": results,
    }
    (log_path / "rollouts.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    if args.training_tier != "free" and not args.allow_paid:
        raise SystemExit("Refusing paid tier without --allow-paid. Use --training-tier free.")

    out_dir = args.out.resolve()
    data_out = out_dir / "converted"
    log_path = out_dir / "run"
    conv = convert_dataset(
        args.data.resolve(),
        data_out,
        val_eval_rows=args.val_eval_rows,
        seed=args.seed,
        validate_renderer=args.validate_renderer,
        max_seq_len=args.max_seq_len,
    )
    if args.dry_run:
        plan = {
            "base_model": BASE_MODEL,
            "training_tier": args.training_tier,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "max_seq_len": args.max_seq_len,
            "output_model_id": args.output_model_id,
            **conv,
        }
        print(json.dumps(plan, indent=2))
        return plan

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise SystemExit("Set FIREWORKS_API_KEY before launching training.")
    if args.training_tier == "free":
        os.environ["FIREWORKS_TRAINING_TIER"] = "free"

    from fireworks.training.sdk import FireworksClient, FiretitanServiceClient
    import training.recipes.sft_loop as sft_loop
    from training.utils import WandBConfig, progress as progress_utils

    log_path.mkdir(parents=True, exist_ok=True)
    progress_utils.log_to_file(str(log_path))

    service = FiretitanServiceClient(
        api_key=api_key,
        base_url="https://api.fireworks.ai/training/v1/serverless",
    )
    checkpoint_client = FireworksClient(api_key=api_key, base_url="https://api.fireworks.ai")
    runtime = LocalSFTRuntime(service=service, checkpoint_client=checkpoint_client)

    config = sft_loop.Config(
        serverless=True,
        close_session_on_exit=False,
        training_tier=args.training_tier,
        log_path=str(log_path),
        base_model=BASE_MODEL,
        tokenizer_model=TOKENIZER_MODEL,
        renderer_name=RENDERER_NAME,
        train_on_what="last_assistant_message",
        dataset=conv["train_path"],
        evaluation_dataset=conv["val_eval_path"],
        generation_eval=False,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pipeline_depth=args.pipeline_depth,
        learning_rate=args.learning_rate,
        group_by_length=True,
        dcp_save_interval=args.dcp_save_interval,
        sampler_save_interval=0,
        save_final_checkpoint=True,
        output_model_id=args.output_model_id,
        wandb=WandBConfig(entity=None, project="r0-glm53-flash-free"),
    )

    t0 = time.monotonic()
    train_result = None
    rollout_result = None
    session_name = None
    try:
        train_result = progress_utils.run_with_progress(
            functools.partial(sft_loop.main, runtime=runtime),
            config,
            run_dir=str(log_path),
            method="sft",
            title="Free Serverless SFT · r0-mini-sft-v1 on GLM 5.3 Flash",
        )
        session_name = service.training_session_name
        if args.rollout_prompts > 0:
            rollout_result = run_in_session_rollouts(
                service=service,
                checkpoint_client=checkpoint_client,
                val_path=Path(conv["val_eval_path"]),
                log_path=log_path,
                num_prompts=args.rollout_prompts,
            )
    finally:
        session_name = session_name or getattr(service, "training_session_name", None)
        summary = {
            "base_model": BASE_MODEL,
            "training_tier": args.training_tier,
            "output_model_id": args.output_model_id,
            "session_name": session_name,
            "wall_time_s": round(time.monotonic() - t0, 1),
            "train_result": train_result,
            "saved_dcp_checkpoints": runtime.saved_checkpoints,
            "rollout_summary": {
                "num_prompts": rollout_result.get("num_prompts") if isinstance(rollout_result, dict) else 0,
                "tool_total": rollout_result.get("tool_total") if isinstance(rollout_result, dict) else 0,
                "tool_name_matches": rollout_result.get("tool_name_matches") if isinstance(rollout_result, dict) else 0,
                "sampler_checkpoint": rollout_result.get("sampler_checkpoint") if isinstance(rollout_result, dict) else None,
            },
        }
        (log_path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if session_name and not args.keep_session:
            try:
                checkpoint_client.delete_training_session(session_name)
            except Exception as exc:
                print(f"Warning: failed to delete training session {session_name}: {exc}", file=sys.stderr)
        service.close()
        checkpoint_client.close()
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert r0-mini-sft-v1 to Fireworks GLM 5.3 Flash JSONL")
    p_conv.add_argument("--data", type=Path, required=True)
    p_conv.add_argument("--out", type=Path, required=True)
    p_conv.add_argument("--val-eval-rows", type=int, default=32)
    p_conv.add_argument("--seed", type=int, default=0)
    p_conv.add_argument("--max-seq-len", type=int, default=16384)
    p_conv.add_argument("--validate-renderer", action="store_true")

    p_train = sub.add_parser("train", help="Launch free-tier LoRA SFT + in-session checkpoint rollouts")
    p_train.add_argument("--data", type=Path, required=True)
    p_train.add_argument("--out", type=Path, required=True)
    p_train.add_argument("--training-tier", choices=["free", "paid"], default="free")
    p_train.add_argument("--allow-paid", action="store_true")
    p_train.add_argument("--lora-rank", type=int, default=16)
    p_train.add_argument("--lora-alpha", type=int, default=32)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--pipeline-depth", type=int, default=4)
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--learning-rate", type=float, default=1e-4)
    p_train.add_argument("--max-seq-len", type=int, default=16384)
    p_train.add_argument("--val-eval-rows", type=int, default=32)
    p_train.add_argument("--dcp-save-interval", type=int, default=25)
    p_train.add_argument("--rollout-prompts", type=int, default=8)
    p_train.add_argument("--output-model-id", default=f"r0-glm53-flash-sft-v1-{time.strftime('%Y%m%d-%H%M')}")
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--validate-renderer", action="store_true")
    p_train.add_argument("--keep-session", action="store_true")
    p_train.add_argument("--dry-run", action="store_true")

    p_del = sub.add_parser("delete-session", help="Delete an open Fireworks training session")
    p_del.add_argument("session_name", help="accounts/<account>/trainingSessions/<id>")

    args = parser.parse_args(argv)
    if args.command == "convert":
        print(json.dumps(convert_dataset(
            args.data.resolve(),
            args.out.resolve(),
            val_eval_rows=args.val_eval_rows,
            seed=args.seed,
            validate_renderer=args.validate_renderer,
            max_seq_len=args.max_seq_len,
        ), indent=2))
        return 0
    if args.command == "delete-session":
        api_key = os.environ.get("FIREWORKS_API_KEY")
        if not api_key:
            raise SystemExit("Set FIREWORKS_API_KEY first.")
        from fireworks.training.sdk import FireworksClient

        client = FireworksClient(api_key=api_key, base_url="https://api.fireworks.ai")
        try:
            client.delete_training_session(args.session_name)
        finally:
            client.close()
        print(f"Deleted {args.session_name}")
        return 0

    run_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
