"""Versioned file model registry: record every eval run, promote only on a golden pass.

    python -m app.evals.registry record --reranker lexical --promote
    python -m app.evals.registry record --reranker cross-encoder --promote
    python -m app.evals.registry show

Layout (plain files, reviewable in a pull request, no server needed):
    registry/runs.jsonl     append-only, one JSON line per eval run
    registry/champion.json  the run currently promoted for serving

A run records the model config (generator, prompt version, reranker, embedder),
the golden-set scores, and the git commit. `promote` refuses a run unless the
golden gate passes. The gate is three rules, each a reason string when it fails:

  1. safety   — every item that must abstain did abstain (no fabricated answer);
  2. floor    — grounded-answer rate >= min_rate;
  3. no regression — rate >= the current champion's rate.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import pathlib
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

REGISTRY_DIR = pathlib.Path(__file__).resolve().parents[2] / "registry"
MIN_RATE = 0.5


class PromotionRefused(RuntimeError):
    def __init__(self, run_id: str, reasons: list[str]) -> None:
        super().__init__(f"run {run_id} not promoted: " + "; ".join(reasons))
        self.reasons = reasons


@dataclass
class EvalRun:
    generator: str
    prompt_version: str
    reranker: str
    embedder: str
    hits: int
    n: int
    abstain_expected: int
    abstain_correct: int
    git_commit: str = ""
    created_at: str = field(
        default_factory=lambda: dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    )
    run_id: str = ""

    def __post_init__(self) -> None:
        if not self.run_id:
            body = json.dumps(asdict(self), sort_keys=True).encode()
            self.run_id = hashlib.sha256(body).hexdigest()[:12]

    @property
    def rate(self) -> float:
        return round(self.hits / self.n, 4) if self.n else 0.0


def golden_gate(run: EvalRun, champion: EvalRun | None, min_rate: float = MIN_RATE) -> list[str]:
    """Return the reasons the run fails the gate; an empty list means it passes."""
    reasons: list[str] = []
    if run.abstain_correct < run.abstain_expected:
        missed = run.abstain_expected - run.abstain_correct
        reasons.append(f"safety: answered {missed} question(s) that must abstain")
    if run.rate < min_rate:
        reasons.append(f"floor: rate {run.rate} < {min_rate}")
    if champion is not None and run.rate < champion.rate:
        reasons.append(f"regression: rate {run.rate} < champion {champion.rate}")
    return reasons


class Registry:
    def __init__(self, root: pathlib.Path = REGISTRY_DIR) -> None:
        self.root = root
        self.runs_path = root / "runs.jsonl"
        self.champion_path = root / "champion.json"

    def record(self, run: EvalRun) -> EvalRun:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.runs_path.open("a") as fh:
            fh.write(json.dumps(asdict(run), sort_keys=True) + "\n")
        return run

    def runs(self) -> list[EvalRun]:
        if not self.runs_path.exists():
            return []
        return [EvalRun(**json.loads(line)) for line in self.runs_path.read_text().splitlines()]

    def get(self, run_id: str) -> EvalRun:
        for run in self.runs():
            if run.run_id == run_id:
                return run
        raise KeyError(run_id)

    def champion(self) -> EvalRun | None:
        if not self.champion_path.exists():
            return None
        return EvalRun(**json.loads(self.champion_path.read_text()))

    def promote(self, run_id: str, *, min_rate: float = MIN_RATE) -> EvalRun:
        run = self.get(run_id)
        reasons = golden_gate(run, self.champion(), min_rate)
        if reasons:
            raise PromotionRefused(run_id, reasons)
        self.champion_path.write_text(json.dumps(asdict(run), indent=2, sort_keys=True) + "\n")
        return run


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
            cwd=REGISTRY_DIR.parent, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run_from_eval(result: dict[str, Any], *, generator: Any, embedder: str) -> EvalRun:
    """Build an EvalRun from a compare_rerank.eval_with_reranker() result."""
    from app.evals.golden import GOLDEN

    must_abstain = {g["query"] for g in GOLDEN if g["expect_decision"] == "abstain"}
    abstain_items = [i for i in result["items"] if i["query"] in must_abstain]
    return EvalRun(
        generator=generator.name,
        prompt_version=getattr(generator, "prompt_version", "none (extractive, no prompt)"),
        reranker=result["reranker"],
        embedder=embedder,
        hits=result["hits"],
        n=result["n"],
        abstain_expected=len(abstain_items),
        abstain_correct=sum(1 for i in abstain_items if i["hit"]),
        git_commit=_git_commit(),
    )


def main() -> None:
    from app import runtime
    from app.evals.compare_rerank import eval_with_reranker

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="run the golden eval and record it")
    rec.add_argument("--reranker", choices=["lexical", "cross-encoder"], default="lexical")
    rec.add_argument("--promote", action="store_true")
    sub.add_parser("show", help="print runs and the champion")
    args = ap.parse_args()
    reg = Registry()

    if args.cmd == "show":
        champ = reg.champion()
        for r in reg.runs():
            mark = "*" if champ and r.run_id == champ.run_id else " "
            print(f"{mark} {r.run_id} {r.created_at} {r.reranker} {r.hits}/{r.n} ({r.rate})")
        return

    if args.reranker == "cross-encoder":
        from app.providers.cross_encoder import CrossEncoderReranker
        reranker: Any = CrossEncoderReranker()
    else:
        from app.providers.offline import LexicalReranker
        reranker = LexicalReranker()
    result = asyncio.run(eval_with_reranker(reranker))
    run = reg.record(
        run_from_eval(result, generator=runtime.GENERATOR, embedder=runtime.EMBEDDER.name)
    )
    print(f"recorded {run.run_id}: {run.reranker} {run.hits}/{run.n} rate={run.rate}")
    if args.promote:
        try:
            reg.promote(run.run_id)
            print(f"promoted {run.run_id}")
        except PromotionRefused as exc:
            print(f"refused: {'; '.join(exc.reasons)}")


if __name__ == "__main__":
    main()
