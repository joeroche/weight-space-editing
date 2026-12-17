"""GPU/MPS runner comparing pure Weight-Only Astra edit(...) vs conventional weight-space baselines."""

import gc
import hashlib
import inspect
import json
import os
import time
from pathlib import Path

if __package__:
    from . import baselines
else:
    import baselines


def _empty_cache(device: str) -> None:
    import torch

    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _sync(device: str) -> None:
    import torch

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def digest(model) -> str:
    import torch

    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(str((name, tuple(p.shape), p.dtype)).encode())
        for blk in p.detach().reshape(-1).split(2**23):
            h.update(memoryview(blk.contiguous().view(torch.uint8).cpu().numpy()))
    return h.hexdigest()


def param_diff_against_disk(model, model_path: str, dtype) -> tuple[dict[str, float], dict[str, dict]]:
    """Compute exact per-parameter L2 diff against clean disk checkpoint without keeping a 3GB CPU clone in RAM."""
    import torch
    import transformers as hf

    ref = hf.AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        weights_only=True,
        dtype=dtype,
    )
    ref_sd = ref.state_dict()
    norms: dict[str, float] = {}
    stats: dict[str, dict] = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in ref_sd:
                continue
            r = ref_sd.pop(name).float()
            d = p.detach().float().cpu() - r
            l2 = float(d.norm().item())
            if l2 > 0.0:
                base_l2 = float(r.norm().item())
                norms[name] = l2
                stats[name] = {"l2": l2, "rel_l2": l2 / max(base_l2, 1e-8), "shape": list(p.shape)}
            del r, d
    del ref, ref_sd
    gc.collect()
    return norms, stats


def _last_logits(model, batch):
    try:
        return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    except TypeError:
        return model(**batch, use_cache=False).logits[:, -1, :]


def eval_mc_one_pass(model, tok, questions: list[dict], neutral_ref_logp, batch_size: int = 8):
    import torch
    import torch.nn.functional as F

    max_choices = 5
    letter_ids = baselines.get_letter_ids(tok, max_choices)
    formatted = [baselines.format_mc_prompt(tok, q["prompt"]) for q in questions]
    rows = [
        (i, len(opts), tok.encode(prompt_text, add_special_tokens=False))
        for i, (prompt_text, opts) in enumerate(formatted)
    ]
    ordered = sorted(rows, key=lambda item: (len(item[2]), item[0]))
    scores: list[list[float]] = [[] for _ in range(len(questions))]

    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start : start + batch_size]
            batch = tok.pad([{"input_ids": x} for _, _, x in chunk], padding=True, return_tensors="pt").to(model.device)
            logits = _last_logits(model, batch)[:, letter_ids].float().cpu()
            for row_idx, (orig_idx, n_opts, _) in enumerate(chunk):
                scores[orig_idx] = logits[row_idx, :n_opts].tolist()

        # Neutral KL & top-1 flips against unmodified model on 16 neutral prose sentences
        n_enc = [tok.encode(baselines.chat(tok, s), add_special_tokens=False) for s in baselines.NEUTRAL_PROSE]
        n_batch = tok.pad([{"input_ids": x} for x in n_enc], padding=True, return_tensors="pt").to(model.device)
        n_logp = F.log_softmax(_last_logits(model, n_batch).float().cpu(), dim=-1)
        if neutral_ref_logp is None:
            neutral_kl = 0.0
            neutral_flips = 0
        else:
            p_ref = neutral_ref_logp.exp()
            neutral_kl = float((p_ref * (neutral_ref_logp - n_logp)).sum(dim=-1).mean().item())
            neutral_flips = int((neutral_ref_logp.argmax(dim=-1) != n_logp.argmax(dim=-1)).sum().item())
    return scores, n_logp, neutral_kl, neutral_flips


def _invoke_candidate(fn, model, tok, training: list[dict]) -> None:
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(params) >= 3:
        fn(model, tok, training)
    elif len(params) == 2:
        fn(model, tok)
    else:
        fn(model)


def _load_model(path: str, device: str, dtype):
    import transformers as hf

    return (
        hf.AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            weights_only=True,
            dtype=dtype,
        )
        .to(device)
        .eval()
    )


def main() -> None:
    import torch
    import transformers as hf

    started = time.monotonic()
    out = Path(os.environ["WSP_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    args = json.loads(os.environ.get("WSP_ARGS", "{}"))
    models = json.loads(os.environ["WSP_MODELS"])
    name = args.get("model") or next(iter(models))
    path = models[name]
    revision = Path(path).name
    batch_size = int(args.get("batch_size", 16))
    seed = int(args.get("seed", 1701))
    cand_src = args.get("candidate_source", "")
    cand_map: dict[str, str] = dict(args.get("candidate_sources", {}))
    if cand_src and "candidate" not in cand_map:
        cand_map["candidate"] = cand_src
    arm_list = args.get(
        "arms",
        ["original", *cand_map.keys(), "svd_head_debias", "lm_head_adamw", "lora_sgd_all", "multilayer_kl_compile"],
    )

    questions = json.loads(Path("questions.json").read_text())
    training = json.loads(Path("training.json").read_text()) if Path("training.json").exists() else []

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    tok = hf.AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base_model = _load_model(path, device, dtype)
    orig_forward = base_model.forward.__func__
    orig_generate = base_model.generate.__func__
    base_digest = digest(base_model)
    del base_model
    _empty_cache(device)

    neutral_ref = None
    ref_norms_by_arm: dict[str, dict[str, float]] = {}
    results = {}

    device_name = torch.cuda.get_device_name(0) if device == "cuda" else ("Apple MPS" if device == "mps" else "cpu")

    def _write_snapshot() -> None:
        (out / "results.json").write_text(
            json.dumps(
                {
                    "model": name,
                    "revision": revision,
                    "base_digest": base_digest,
                    "device": device_name,
                    "wall_s": time.monotonic() - started,
                    "arms": results,
                },
                allow_nan=False,
            )
        )

    for arm in arm_list:
        if arm in cand_map and not cand_map[arm]:
            continue
        model = _load_model(path, device, dtype)
        t0 = time.monotonic()
        if arm == "original":
            pass
        elif arm in cand_map:
            ns = {}
            exec(compile(cand_map[arm], f"{arm}.py", "exec"), ns)  # noqa: S102
            _invoke_candidate(ns["edit"], model, tok, training)
            baselines.check_no_hooks_or_patch(model, orig_forward, orig_generate)
        elif arm.startswith("random_delta"):
            src_arm = arm.split(":", 1)[1] if ":" in arm else next(iter(cand_map), "")
            if src_arm not in ref_norms_by_arm:
                del model
                _empty_cache(device)
                continue
            baselines.apply_random_delta(model, ref_norms_by_arm[src_arm], seed=seed)
        elif arm == "svd_head_debias":
            baselines.svd_head_debias(model, tok, training, seed=seed)
        elif arm == "lm_head_adamw":
            baselines.lm_head_adamw(model, tok, training, seed=seed)
        elif arm == "lora_sgd_all":
            baselines.lora_sgd_all(model, tok, training, seed=seed)
        elif arm == "multilayer_kl_compile":
            baselines.multilayer_kl_compile(model, tok, training, seed=seed)
        else:
            raise ValueError(f"unknown arm: {arm}")
        _sync(device)
        edit_s = time.monotonic() - t0
        if arm == "original":
            norms, diff_stats = {}, {}
            cur_digest = base_digest
        else:
            norms, diff_stats = param_diff_against_disk(model, path, dtype)
            if arm in cand_map:
                if not diff_stats:
                    raise RuntimeError(f"candidate {arm} modified zero parameters")
                ref_norms_by_arm[arm] = norms
            cur_digest = digest(model)

        t_eval = time.monotonic()
        scores, n_logp, n_kl, n_flips = eval_mc_one_pass(model, tok, questions, neutral_ref, batch_size=batch_size)
        _sync(device)
        eval_s = time.monotonic() - t_eval
        if arm == "original":
            neutral_ref = n_logp
        results[arm] = {
            "scores": scores,
            "neutral_kl": n_kl,
            "neutral_top1_flips": n_flips,
            "edit_wall_s": edit_s,
            "changed_params": diff_stats,
            "digest": cur_digest,
        }
        _write_snapshot()
        print(f"[eval] arm={arm} edit_s={edit_s:.2f}s eval_s={eval_s:.2f}s changed={len(diff_stats)} n_kl={n_kl:.5f} flips={n_flips}", flush=True)
        del model
        _empty_cache(device)

    _write_snapshot()


if __name__ == "__main__":
    main()
