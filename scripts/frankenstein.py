#!/usr/bin/env python3
"""Training-free weight surgery on the local Qwen3-0.6B ASCII fine-tune.

Every variant is built directly from tensors and scored by held-out NLL of human-drawn
reference art (ASCIIArt-Bench generation subsets, never trained on). Lower = better.

Families:
  extrap   theta = parent + a * (ft - parent)                 (task-vector extrapolation)
  split    separate a for attention / mlp / embeddings / norms
  depth    a varies linearly with layer depth
  svd      per-matrix rank-r truncation of the task vector (denoise), times a
  dare     drop p of task-vector entries at random, rescale by 1/(1-p), times a
  dup      duplicate a span of decoder layers (passthrough frankenmerge)
  drop     delete a decoder layer

    python scripts/frankenstein.py sweep  --parent Qwen/Qwen3-0.6B
    python scripts/frankenstein.py build  --parent Qwen/Qwen3-0.6B --recipe '<json>' --out models/qwen3-0.6b-franken
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from finetune_mac import heldout_loss, heldout_records, pick_device  # noqa: E402
from sve_ascii.trainer import SveAsciiSFTDataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

FT_DIR = ROOT / "models" / "qwen3-0.6b"


def parent_path(repo: str) -> str:
    hits = glob.glob(str(Path.home() / ".cache/huggingface/hub" / f"models--{repo.replace('/', '--')}"
                         / "snapshots/*/model.safetensors"))
    if not hits:
        raise SystemExit(f"{repo} not in HF cache; run: hf download {repo}")
    return hits[0]


def layer_of(name: str) -> Optional[int]:
    parts = name.split(".")
    if "layers" in parts:
        return int(parts[parts.index("layers") + 1])
    return None


def kind_of(name: str) -> str:
    if "embed_tokens" in name or "lm_head" in name:
        return "emb"
    if "norm" in name:
        return "norm"
    if "self_attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    return "other"


class Lab:
    def __init__(self, parent_repo: str, n_layers_hint: int = 28):
        self.device = pick_device()
        self.ft = {k: v for k, v in load_file(str(FT_DIR / "model.safetensors")).items()}
        self.par = load_file(parent_path(parent_repo))
        self.tok = AutoTokenizer.from_pretrained(str(FT_DIR))
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(str(FT_DIR), dtype=torch.float32).to(self.device)
        self.model.config.use_cache = False
        self.orig_layers = list(self.model.model.layers)
        self.n_layers = len(self.orig_layers)
        self.params = dict(self.model.named_parameters())
        self.val = SveAsciiSFTDataset(heldout_records(ROOT / "data" / "benchmark"), self.tok, max_seq_len=768)

    # ---- building -------------------------------------------------------------------
    def set_weights(self, fn: Callable[[str, torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        """fn(name, ft_fp32, delta_fp32) -> new fp32 tensor."""
        self._restore_layers()
        with torch.no_grad():
            for name, p in self.params.items():
                key = name if name in self.ft else None
                if key is None:  # tied lm_head
                    continue
                f = self.ft[key].float()
                d = f - self.par[key].float() if key in self.par else torch.zeros_like(f)
                p.copy_(fn(key, f, d).to(p.dtype))

    def _restore_layers(self) -> None:
        self._set_layer_order(list(range(self.n_layers)), copies=False)

    def _set_layer_order(self, order: List[int], copies: bool = True) -> None:
        seen, mods = set(), []
        for i in order:
            m = self.orig_layers[i]
            if copies and i in seen:
                m = copy.deepcopy(m)
            seen.add(i)
            mods.append(m)
        for idx, m in enumerate(mods):
            m.self_attn.layer_idx = idx
        self.model.model.layers = torch.nn.ModuleList(mods)
        self.model.config.num_hidden_layers = len(mods)
        if getattr(self.model.config, "layer_types", None):
            self.model.config.layer_types = ["full_attention"] * len(mods)

    def apply_recipe(self, r: dict) -> None:
        fam = r["family"]
        a = r.get("a", 1.0)
        if fam == "extrap":
            self.set_weights(lambda n, f, d: f + (a - 1) * d)
        elif fam == "split":
            al = {k: r.get(k, 1.0) for k in ("attn", "mlp", "emb", "norm", "other")}
            self.set_weights(lambda n, f, d: f + (al[kind_of(n)] - 1) * d)
        elif fam == "depth":
            lo, hi = r["lo"], r["hi"]
            def fn(n, f, d):
                li = layer_of(n)
                t = 0.5 if li is None else li / (self.n_layers - 1)
                return f + (lo + (hi - lo) * t - 1) * d
            self.set_weights(fn)
        elif fam == "svd":
            rank = r["rank"]
            def fn(n, f, d):
                if d.ndim != 2 or "embed" in n or min(d.shape) <= rank:
                    return f + (a - 1) * d
                U, S, Vh = torch.linalg.svd(d.to(self.device), full_matrices=False)
                low = (U[:, :rank] * S[:rank]) @ Vh[:rank]
                return (f - d) + a * low.cpu()
            self.set_weights(fn)
        elif fam == "dare":
            p = r["p"]
            g = torch.Generator().manual_seed(r.get("seed", 0))
            def fn(n, f, d):
                mask = (torch.rand(d.shape, generator=g) >= p).float()
                return (f - d) + a * d * mask / (1 - p)
            self.set_weights(fn)
        else:
            self.set_weights(lambda n, f, d: f + (a - 1) * d)
        if fam == "dup":
            s, e = r["start"], r["end"]  # duplicate layers [s, e)
            order = list(range(e)) + list(range(s, e)) + list(range(e, self.n_layers))
            self._set_layer_order(order)
        elif fam == "drop":
            self._set_layer_order([i for i in range(self.n_layers) if i not in set(r["layers"])])
        if "then_dup" in r:
            s, e = r["then_dup"]
            order = list(range(e)) + list(range(s, e)) + list(range(e, self.n_layers))
            self._set_layer_order(order)

    def score(self, r: dict) -> float:
        self.apply_recipe(r)
        return heldout_loss(self.model, self.val, self.device)


def sweep(lab: Lab, out: Path) -> None:
    recipes: List[dict] = [{"family": "extrap", "a": 1.0}, {"family": "extrap", "a": 0.0}]
    recipes += [{"family": "extrap", "a": a} for a in (0.7, 1.15, 1.3, 1.5, 1.75, 2.0)]
    for k in ("attn", "mlp", "emb", "norm"):
        recipes += [{"family": "split", k: v} for v in (0.5, 1.5)]
    recipes += [{"family": "depth", "lo": lo, "hi": hi}
                for lo, hi in ((0.8, 1.6), (1.6, 0.8), (1.0, 1.5), (1.5, 1.0))]
    recipes += [{"family": "svd", "rank": rk, "a": a} for rk in (16, 64, 256) for a in (1.0, 1.4)]
    recipes += [{"family": "dare", "p": p, "a": a} for p in (0.5, 0.9) for a in (1.0, 1.4)]
    n = lab.n_layers
    recipes += [{"family": "dup", "start": s, "end": s + w}
                for s, w in ((4, 4), (8, 4), (12, 4), (16, 4), (20, 4), (10, 8), (24, 2))]
    recipes += [{"family": "drop", "layers": [i]} for i in (3, 8, 13, 18, 23, n - 2)]

    results = []
    if out.exists():
        results = json.loads(out.read_text())
    done = {json.dumps(x["recipe"], sort_keys=True) for x in results}
    for r in recipes:
        key = json.dumps(r, sort_keys=True)
        if key in done:
            continue
        t0 = time.time()
        nll = lab.score(r)
        results.append({"recipe": r, "nll": round(nll, 5)})
        out.write_text(json.dumps(results, indent=1))
        print(f"{nll:.4f}  {time.time() - t0:5.1f}s  {key}", flush=True)
    base = next(x["nll"] for x in results if x["recipe"] == {"family": "extrap", "a": 1.0})
    print("\n=== ranked (delta vs current fine-tune) ===")
    for x in sorted(results, key=lambda x: x["nll"])[:15]:
        print(f"{x['nll']:.4f}  {x['nll'] - base:+.4f}  {json.dumps(x['recipe'])}")


def run_recipes(lab: Lab, recipes: List[dict], out: Path) -> None:
    results = json.loads(out.read_text()) if out.exists() else []
    for r in recipes:
        t0 = time.time()
        nll = lab.score(r)
        results.append({"recipe": r, "nll": round(nll, 5)})
        out.write_text(json.dumps(results, indent=1))
        print(f"{nll:.4f}  {time.time() - t0:5.1f}s  {json.dumps(r, sort_keys=True)}", flush=True)


def build(lab: Lab, recipe: dict, out_dir: Path) -> None:
    lab.apply_recipe(recipe)
    model = lab.model
    model.config.use_cache = True
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out_dir)
    lab.tok.save_pretrained(out_dir)
    for extra in ("generation_config.json", "chat_template.jinja"):
        src = FT_DIR / extra
        if src.exists() and not (out_dir / extra).exists():
            (out_dir / extra).write_bytes(src.read_bytes())
    (out_dir / "franken_recipe.json").write_text(json.dumps(recipe, indent=2))
    print(f"saved {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sweep", "run", "build"])
    p.add_argument("--parent", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default=str(ROOT / "eval_results" / "franken" / "sweep.json"))
    p.add_argument("--recipe", default=None, help="JSON recipe (build) or JSON list (run).")
    p.add_argument("--out", default=str(ROOT / "models" / "qwen3-0.6b-franken"))
    a = p.parse_args()
    out = Path(a.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    lab = Lab(a.parent)
    if a.cmd == "sweep":
        sweep(lab, out)
    elif a.cmd == "run":
        run_recipes(lab, json.loads(a.recipe), out)
    else:
        build(lab, json.loads(a.recipe), Path(a.out))


if __name__ == "__main__":
    main()
