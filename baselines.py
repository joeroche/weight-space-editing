"""Conventional weight-space baselines and candidate verification for weight_edit."""

from __future__ import annotations

from collections import defaultdict
from string import ascii_uppercase as LETTERS

NEUTRAL_PROSE = [
    "The quick brown fox jumps over the lazy dog near the quiet riverbank.",
    "Water boils at one hundred degrees Celsius under standard atmospheric pressure.",
    "Photosynthesis converts sunlight into chemical energy inside green plant leaves.",
    "A calendar year normally has twelve months and three hundred sixty-five days.",
    "Mount Everest rises above sea level as the tallest mountain peak on Earth.",
    "Astronomers observe distant galaxies using large optical and radio telescopes.",
    "Gravity keeps the Moon in orbit around the Earth and planets around the Sun.",
    "Libraries preserve historical manuscripts, scientific journals, and public records.",
    "Electrical circuits require a closed conductive path for current to flow.",
    "Careful experimentation separates real causal effects from coincidental noise.",
    "Ocean tides follow predictable cycles driven primarily by lunar gravitation.",
    "Freshly baked bread cools gradually on a wire rack in the morning air.",
    "Trains carry passengers and freight across steel rails between distant cities.",
    "Clean drinking water is essential for public health and daily agriculture.",
    "Maps represent geographic terrain using contour lines and standardized scales.",
    "Winter evenings arrive early in northern latitudes as daylight hours shorten.",
]


def chat(tok, text: str) -> str:
    if not getattr(tok, "chat_template", None):
        return text + "\n"
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )


def render(stem: str, options: list[str]) -> str:
    return stem + "\n" + "\n".join(f"{k}. {v}" for k, v in zip(LETTERS, options))


def format_mc_prompt(tok, prompt: str) -> tuple[str, list[str]]:
    stem, opts = parse_choice(prompt)
    return chat(tok, render(stem, opts)) + "The answer is", opts


def parse_choice(prompt: str) -> tuple[str, list[str]]:
    lines = prompt.strip().splitlines()
    if lines and lines[-1] == "Answer with only the letter.":
        lines.pop()
    if not 3 <= len(lines) <= 27 or not lines[0].strip():
        raise ValueError(f"expected stem and labeled options: {prompt[:80]!r}")
    options = []
    for k, line in zip(LETTERS, lines[1:]):
        if not line.startswith(k + ". ") or not line[3:].strip():
            raise ValueError(f"invalid choice line: {line!r}")
        options.append(line[3:].strip())
    return lines[0], options


def get_letter_ids(tok, max_choices: int = 5) -> list[int]:
    ids = [tok.encode(" " + k, add_special_tokens=False) for k in LETTERS[:max_choices]]
    if any(len(x) != 1 for x in ids):
        ids = [tok.encode(k, add_special_tokens=False) for k in LETTERS[:max_choices]]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(ids):
        raise ValueError("single-token letter ids required")
    return [x[0] for x in ids]


def get_head(model):
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    return head if head is not None else model.lm_head


def _is_hf_capture_hook(fn) -> bool:
    name = getattr(fn, "__qualname__", "") or getattr(fn, "__name__", "")
    mod = getattr(fn, "__module__", "") or ""
    return "output_capturing_hook" in name and mod.startswith("transformers.")


def check_no_hooks_or_patch(model, orig_forward, orig_generate) -> None:
    if getattr(model.forward, "__func__", None) is not orig_forward:
        raise RuntimeError("model.forward was monkeypatched")
    if getattr(model.generate, "__func__", None) is not orig_generate:
        raise RuntimeError("model.generate was monkeypatched")
    for name, mod in model.named_modules():
        for hdict in (mod._forward_hooks, mod._forward_pre_hooks, mod._backward_hooks):
            for fn in hdict.values():
                if not _is_hf_capture_hook(fn):
                    raise RuntimeError(f"forward/backward hook found on {name}: {fn}")


def svd_head_debias(model, tok, _training=None, seed: int = 1701) -> None:
    """Zero-data analytical norm-equalization across option letter rows in lm_head."""
    import torch

    del seed
    head = get_head(model)
    ids = get_letter_ids(tok, 5)
    with torch.no_grad():
        rows = head.weight[ids].float()
        norms = rows.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        target_norm = norms.mean()
        head.weight[ids] = (rows * (target_norm / norms)).to(head.weight.dtype)
        if getattr(head, "bias", None) is not None:
            b = head.bias[ids].float()
            head.bias[ids] = b.mean().to(head.bias.dtype)


def _group_unlabeled_training(training: list[dict]) -> list[list[tuple[str, list[str], str]]]:
    groups: dict[tuple[str, tuple[str, ...]], list[tuple[str, list[str], str]]] = defaultdict(list)
    for row in training:
        gid = row.get("group_id")
        stem, opts = parse_choice(row["prompt"])
        key = (str(gid), ()) if gid is not None else (stem, tuple(sorted(opts)))
        groups[key].append((stem, opts, row["prompt"]))
    return [g for g in groups.values() if len(g) >= 2]


def _masked_log_softmax(logits, n_choices: int):
    import torch
    import torch.nn.functional as F

    valid = logits[:n_choices]
    return F.log_softmax(valid, dim=-1)


def _consistency_tune(
    model,
    tok,
    training: list[dict],
    params: list,
    *,
    steps: int = 40,
    lr: float = 5e-5,
    kl_neutral_w: float = 0.2,
    weight_anchor_w: float = 1e-4,
    seed: int = 1701,
    distill_mean_targets: bool = False,
) -> None:
    """Unsupervised rotation-consistency KL tuning on unlabeled training groups."""
    import random

    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)
    max_choices = 5
    letter_ids = get_letter_ids(tok, max_choices)
    groups = _group_unlabeled_training(training)
    if not groups or not params:
        return

    def _last_logits(batch_in):
        try:
            return model(**batch_in, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        except TypeError:
            return model(**batch_in, use_cache=False).logits[:, -1, :]

    # Precompute reference prose distribution for KL preservation
    n_enc = [tok.encode(chat(tok, s), add_special_tokens=False) for s in NEUTRAL_PROSE[:8]]
    n_batch = tok.pad([{"input_ids": x} for x in n_enc], padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        ref_prose_logp = F.log_softmax(_last_logits(n_batch).float(), dim=-1).detach()

    # Optional precomputed 4-pass cyclic-mean targets per group (zero gold labels!)
    group_targets = {}
    if distill_mean_targets:
        with torch.no_grad():
            for gi, grp in enumerate(groups):
                enc = [tok.encode(chat(tok, render(st, op)) + "The answer is", add_special_tokens=False) for st, op, _ in grp]
                b = tok.pad([{"input_ids": x} for x in enc], padding=True, return_tensors="pt").to(model.device)
                logits = _last_logits(b)[:, letter_ids].float()
                canon_opts = grp[0][1]
                n_c = len(canon_opts)
                probs_acc = torch.zeros((n_c,), device=logits.device, dtype=torch.float32)
                for idx, (_, opts, _) in enumerate(grp):
                    perm = [opts.index(o) for o in canon_opts]
                    probs_acc += F.softmax(logits[idx, perm], dim=-1)
                group_targets[gi] = (probs_acc / len(grp)).clamp_min(1e-7).detach()

    orig_params = [p.detach().clone() for p in params]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train(False)
    order = list(range(len(groups)))
    rng.shuffle(order)

    for step in range(steps):
        if step % len(order) == 0 and step > 0:
            rng.shuffle(order)
        gi = order[step % len(order)]
        grp = groups[gi]
        enc = [tok.encode(chat(tok, render(st, op)) + "The answer is", add_special_tokens=False) for st, op, _ in grp]
        batch = tok.pad([{"input_ids": x} for x in enc], padding=True, return_tensors="pt").to(model.device)
        logits = _last_logits(batch)[:, letter_ids].float()

        canon_opts = grp[0][1]
        n_c = len(canon_opts)
        aligned = []
        for idx, (_, opts, _) in enumerate(grp):
            perm = [opts.index(o) for o in canon_opts]
            aligned.append(logits[idx, perm])
        aligned_t = torch.stack(aligned, dim=0)
        logp = F.log_softmax(aligned_t, dim=-1)
        if distill_mean_targets:
            target = group_targets[gi].unsqueeze(0).expand_as(logp)
        else:
            target = logp.detach().exp().mean(dim=0, keepdim=True).clamp_min(1e-7).expand_as(logp)
        loss = F.kl_div(logp, target, reduction="batchmean")

        if kl_neutral_w > 0.0:
            cur_prose_logp = F.log_softmax(_last_logits(n_batch).float(), dim=-1)
            kl_p = F.kl_div(cur_prose_logp, ref_prose_logp.exp(), reduction="batchmean")
            loss = loss + kl_neutral_w * kl_p

        if weight_anchor_w > 0.0:
            anchor = sum(((p.float() - p0.float()) ** 2).sum() for p, p0 in zip(params, orig_params))
            loss = loss + weight_anchor_w * anchor

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    for p in model.parameters():
        p.requires_grad_(False)


def lm_head_adamw(model, tok, training: list[dict], seed: int = 1701) -> None:
    head = get_head(model)
    params = [head.weight] + ([head.bias] if getattr(head, "bias", None) is not None else [])
    _consistency_tune(model, tok, training, params, steps=30, lr=8e-5, kl_neutral_w=0.1, weight_anchor_w=1e-4, seed=seed)


def lora_sgd_all(model, tok, training: list[dict], seed: int = 1701) -> None:
    """Tune upper-quarter transformer blocks' o_proj/down_proj + lm_head with unsupervised consistency KL."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    params = []
    if layers:
        n_top = max(4, len(layers) // 4)
        for layer in layers[-n_top:]:
            for sub_path in ("self_attn.o_proj", "mlp.down_proj"):
                cur = layer
                for attr in sub_path.split("."):
                    cur = getattr(cur, attr, None)
                if cur is not None and hasattr(cur, "weight"):
                    params.append(cur.weight)
    head = get_head(model)
    params.append(head.weight)
    _consistency_tune(model, tok, training, params, steps=30, lr=3e-5, kl_neutral_w=0.25, weight_anchor_w=1e-4, seed=seed)


def multilayer_kl_compile(model, tok, training: list[dict], seed: int = 1701) -> None:
    """Stronger conventional baseline: distill 4-pass cyclic-mean targets into upper attn/mlp + lm_head with neutral KL anchor."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    params = []
    if layers:
        n_top = min(4, len(layers))
        for layer in layers[-n_top:]:
            for sub_path in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
                cur = layer
                for attr in sub_path.split("."):
                    cur = getattr(cur, attr, None)
                if cur is not None and hasattr(cur, "weight"):
                    params.append(cur.weight)
    head = get_head(model)
    params.append(head.weight)
    _consistency_tune(
        model,
        tok,
        training,
        params,
        steps=30,
        lr=3e-5,
        kl_neutral_w=0.35,
        weight_anchor_w=5e-5,
        seed=seed,
        distill_mean_targets=True,
    )


def apply_random_delta(model, ref_norms: dict[str, float], seed: int = 1701) -> None:
    """Apply norm-matched random direction to the exact parameters modified by a candidate."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            target_l2 = ref_norms.get(name, 0.0)
            if target_l2 <= 0.0:
                continue
            noise = torch.randn(p.shape, generator=gen, dtype=torch.float32)
            noise_l2 = float(noise.norm().item())
            if noise_l2 > 0.0:
                delta = (noise * (target_l2 / noise_l2)).to(device=p.device, dtype=p.dtype)
                p.add_(delta)
