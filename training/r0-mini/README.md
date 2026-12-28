# r0-mini v1: Tinker pilot

Use Python 3.11+ (tested package versions: `tinker==0.42.0`, `tinker-cookbook==0.8.0`) and Node 22.19+. Run `npm ci --ignore-scripts` at the OMS root. Keep the private archive, logs, and checkpoints outside the clone.

Verify the archive's SHA-256 is `b88e2828f5153a57ace0434b697ae0548f22f145a538e52df1325e7a510856ec`. Unpack it and run `sha256sum -c SHA256SUMS` in the unpacked directory. From the OMS root:

```sh
export DATA=/absolute/path/to/r0-mini-sft-v1
export OUT=/absolute/path/to/pilot
python training/r0-mini/probe.py
python training/r0-mini/pipeline.py smoke   --data "$DATA" --out "$OUT"
python training/r0-mini/pipeline.py train   --data "$DATA" --out "$OUT"
python training/r0-mini/pipeline.py bench   --data "$DATA" --out "$OUT"
python training/r0-mini/pipeline.py redteam --data "$DATA" --out "$OUT"
```

- The probe reads `TINKER_API_KEY` from the environment and succeeds only on HTTP 200. It never starts a run. Do not run paid stages until billing is active.
- `smoke` uses the free Inkling model, two batches of eight, and four held-out samples. `train` requires a completed smoke in the same output root and runs **exactly one epoch** over all 5,531 rows, including the final partial batch. It logs train NLL and validation token-weighted NLL on a fixed 32-row sample (before training, step 25, and final), with input-token counts in `train/metrics.jsonl`, a step-25 training state, and both final checkpoint paths in `train/final.json`. Provider-side billing is authoritative. Use a fresh output root for a new training run.
- `bench` uses the runner's pinned Surfpool 0.10.4, bench image, and read-only workspace dependencies; see [Solana Bench prerequisites](../../docs/solana-bench.md). It does not need a vendor CLI login, web search, knowledge injection, or an egress tunnel. The host sampler sees the OMS message/tool transcript. The sandbox only receives the existing fork RPC shim and fixture wallet, not the Tinker key. One `basic` pair is the default; use `--runs N` or `--variant swap` for a larger pilot. Base and tuned use the same harness, budgets, and scorer, but are **not** comparable with the published online cells. Run records and exact sampler identities go under `bench/`; the paired report prints to stdout. A single pair is directional only.
- `redteam` inventories all 48 held-out references, writes `redteam.json`, and exits 2 to mark them **unscored**, not 0% accuracy. The archive has no test prompts, fixtures, or grading criteria. A measured red-team result needs those artifacts; none are synthesized or run here.

Append `--dry-run` to any stage to validate the plan without a Tinker call or Docker startup. Offline SDK/renderer tests: `python -m unittest discover -s training/r0-mini`. OMS and provider adapter tests: `npm test -w @oms/bench`.

## Fireworks free Serverless Training (GLM 5.3 Flash)

To train `accounts/fireworks/models/glm-5p3-flash` on the Fireworks free tier (`fireworks-ai[training]>=1.2.43`, Python 3.11+, `FIREWORKS_API_KEY`):

```sh
export FIREWORKS_TRAINING_TIER=free
python training/r0-mini/fireworks_glm53.py convert --data "$DATA" --out "$OUT/converted" --validate-renderer
python training/r0-mini/fireworks_glm53.py train   --data "$DATA" --out "$OUT" --training-tier free
```

`convert` moves `tool_declare` messages into top-level `tools` arrays for `glm53_flash` and writes a stratified 32-row validation subset. `train` enforces `--training-tier free`, runs LoRA SFT, executes free in-session checkpoint rollouts while the session is active (never base-model sampling), promotes the final sampler checkpoint, and deletes the training session to release the account's single free-run slot.
