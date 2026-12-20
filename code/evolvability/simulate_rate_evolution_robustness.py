#!/usr/bin/env python3
"""
Robustness extensions for the mutation-rate modifier simulation.

This script preserves the same overall workflow as simulate_rate_evolution.py:
raw trajectory CSV -> summary CSV -> terminal CSV -> PNG/PDF trajectory plots -> params JSON.

It adds controlled robustness variants for the Fig. 1e concern:
  - alternative monotone fitness/viability kernels
  - weighted mismatch instead of plain Hamming mismatch
  - episodic or bursty target movement instead of continuous per-site movement
  - optional parent/offspring selection-stage variants

For compatibility with older helper scripts, the output keeps legacy aliases
init_U and mean_U, while also writing the preferred notation init_T and mean_T.
"""

import argparse
import json
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


# -----------------------------
# Variant definitions
# -----------------------------

@dataclass(frozen=True)
class Variant:
    name: str
    fitness_kernel: str = "exp"
    env_mode: str = "per_site"
    weighted_sites: bool = False
    selection_stage: str = "both"
    note: str = ""


def default_variants(kind: str) -> List[Variant]:
    """Return named robustness variants."""
    minimal = [
        Variant("baseline_exp", fitness_kernel="exp", env_mode="per_site", weighted_sites=False,
                note="Original exponential mismatch fitness with per-site target flips."),
        Variant("logistic", fitness_kernel="logistic", env_mode="per_site", weighted_sites=False,
                note="Smooth threshold-like viability as a logistic function of mismatch."),
        Variant("threshold", fitness_kernel="threshold", env_mode="per_site", weighted_sites=False,
                note="Hard threshold viability as a function of mismatch."),
        Variant("rank", fitness_kernel="rank", env_mode="per_site", weighted_sites=False,
                note="Rank-based selection on mismatch, removing dependence on absolute mismatch scale."),
        Variant("weighted_exp", fitness_kernel="exp", env_mode="per_site", weighted_sites=True,
                note="Exponential fitness using fixed site-specific mismatch weights."),
        Variant("episodic_env", fitness_kernel="exp", env_mode="episodic", weighted_sites=False,
                note="Exponential fitness with episodic target changes instead of continuous per-site changes."),
    ]

    extended = minimal + [
        Variant("quadratic", fitness_kernel="quadratic", env_mode="per_site", weighted_sites=False,
                note="Stretched/stronger penalty: exp(-c d^2/n)."),
        Variant("sqrt_exp", fitness_kernel="sqrt_exp", env_mode="per_site", weighted_sites=False,
                note="Weaker concave penalty: exp(-c sqrt(d))."),
        Variant("bursty_env", fitness_kernel="exp", env_mode="bursty", weighted_sites=False,
                note="Exponential fitness with bursty target changes."),
        Variant("offspring_only", fitness_kernel="exp", env_mode="per_site", weighted_sites=False,
                selection_stage="offspring_only",
                note="Uniform parent sampling followed by offspring viability selection."),
        Variant("parent_only", fitness_kernel="exp", env_mode="per_site", weighted_sites=False,
                selection_stage="parent_only",
                note="Fitness-weighted parent sampling followed by uniform offspring survival."),
    ]

    if kind == "minimal":
        return minimal
    if kind == "extended":
        return extended
    raise ValueError(f"Unknown variant set: {kind}")


# -----------------------------
# Core simulation helpers
# -----------------------------

def safe_prob_from_fitness(fitness: np.ndarray) -> np.ndarray:
    f = np.asarray(fitness, dtype=float)
    f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    f = np.maximum(f, 0.0) + 1e-16
    s = f.sum()
    if not np.isfinite(s) or s <= 0:
        return np.full(len(f), 1.0 / len(f))
    return f / s


def mismatch_values(genomes: np.ndarray, target: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    mism = genomes != target
    if weights is None:
        return np.count_nonzero(mism, axis=1).astype(float)
    return mism.astype(float) @ weights


def fitness_from_mismatch(
    d: np.ndarray,
    kernel: str,
    n: int,
    mismatch_cost: float,
    logistic_mid_frac: float,
    logistic_slope: float,
    threshold_frac: float,
    threshold_epsilon: float,
    rank_strength: float,
) -> np.ndarray:
    d = np.asarray(d, dtype=float)

    if kernel == "exp":
        return np.exp(-mismatch_cost * d)

    if kernel == "quadratic":
        return np.exp(-mismatch_cost * (d ** 2) / max(float(n), 1.0))

    if kernel == "sqrt_exp":
        return np.exp(-mismatch_cost * np.sqrt(np.maximum(d, 0.0)))

    if kernel == "logistic":
        mid = logistic_mid_frac * n
        z = logistic_slope * (d - mid)
        z = np.clip(z, -700, 700)
        return 1.0 / (1.0 + np.exp(z))

    if kernel == "threshold":
        r = threshold_frac * n
        return np.where(d <= r, 1.0, threshold_epsilon)

    if kernel == "rank":
        # Lower mismatch is better. Stable ranking avoids randomness inside ties.
        order = np.argsort(d, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(d), dtype=float)
        denom = max(len(d) - 1, 1)
        return np.exp(-rank_strength * ranks / denom)

    raise ValueError(f"Unknown fitness kernel: {kernel}")


def update_target(
    target: np.ndarray,
    rng: np.random.Generator,
    p_env_site: float,
    env_mode: str,
    generation: int,
    episode_period: int,
    burst_prob: float,
) -> None:
    n = len(target)
    if p_env_site <= 0 or env_mode == "static":
        return

    if env_mode == "per_site":
        mask = rng.random(n) < p_env_site
        target ^= mask
        return

    if env_mode == "episodic":
        if episode_period <= 0:
            raise ValueError("episode_period must be positive for episodic env_mode")
        # Match the long-run expected number of flips to per-site turnover.
        if (generation + 1) % episode_period == 0:
            mean_flips = n * p_env_site * episode_period
            k = int(rng.poisson(mean_flips))
            k = max(1, min(n, k))
            idx = rng.choice(n, size=k, replace=False)
            target[idx] ^= True
        return

    if env_mode == "bursty":
        if burst_prob <= 0:
            raise ValueError("burst_prob must be positive for bursty env_mode")
        if rng.random() < burst_prob:
            mean_flips = n * p_env_site / burst_prob
            k = int(rng.poisson(mean_flips))
            k = max(1, min(n, k))
            idx = rng.choice(n, size=k, replace=False)
            target[idx] ^= True
        return

    raise ValueError(f"Unknown env_mode: {env_mode}")


def evolve_population(
    # Population and genome
    N: int = 400,
    n: int = 80,
    G: int = 10000,
    init_T: float = 0.05,
    # Mutation modifier parameters
    mu_floor: float = 0.00125,
    mu_cap: float = 0.20,
    modifier_mut_prob: float = 0.05,
    log_step_sd: float = 0.18,
    # Selection and environment
    mismatch_cost: float = 0.28,
    p_env_site: float = 0.0125,
    offspring_pool_factor: int = 2,
    fitness_kernel: str = "exp",
    env_mode: str = "per_site",
    weighted_sites: bool = False,
    selection_stage: str = "both",
    logistic_mid_frac: float = 0.10,
    logistic_slope: float = 0.80,
    threshold_frac: float = 0.10,
    threshold_epsilon: float = 1e-3,
    rank_strength: float = 4.0,
    episode_period: int = 50,
    burst_prob: float = 0.02,
    # Reproducibility/labels
    seed: int = 0,
    variant_name: str = "baseline_exp",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    genomes = np.zeros((N, n), dtype=np.bool_)
    target = np.zeros(n, dtype=np.bool_)
    mu = np.full(N, init_T / n, dtype=float)
    mu = np.clip(mu, mu_floor, mu_cap)

    weights = None
    if weighted_sites:
        # Fixed positive weights, normalized to mean 1. This preserves the scale of d.
        weights = rng.lognormal(mean=0.0, sigma=0.65, size=n)
        weights = weights / weights.mean()

    rows = []
    for g in range(G + 1):
        parent_mismatches = mismatch_values(genomes, target, weights)
        parent_fitness = fitness_from_mismatch(
            parent_mismatches, fitness_kernel, n, mismatch_cost,
            logistic_mid_frac, logistic_slope, threshold_frac, threshold_epsilon,
            rank_strength,
        )

        mean_T = float(n * mu.mean())
        median_T = float(n * np.median(mu))
        sd_T = float(n * mu.std(ddof=1)) if len(mu) > 1 else 0.0

        rows.append({
            "variant_name": variant_name,
            "fitness_kernel": fitness_kernel,
            "env_mode": env_mode,
            "weighted_sites": bool(weighted_sites),
            "selection_stage": selection_stage,
            "generation": g,
            "mean_T": mean_T,
            "median_T": median_T,
            "sd_T": sd_T,
            # Legacy aliases for compatibility with older plotting/summary scripts.
            "mean_U": mean_T,
            "median_U": median_T,
            "sd_U": sd_T,
            "mean_parent_mismatches": float(parent_mismatches.mean()),
            "mean_parent_fitness": float(parent_fitness.mean()),
            "p_env_site": float(p_env_site),
            "expected_env_flips": float(n * p_env_site),
            "init_T": float(init_T),
            "init_U": float(init_T),
            "mismatch_cost": float(mismatch_cost),
            "seed": int(seed),
            "N": int(N),
            "genome_length": int(n),
        })

        if g == G:
            break

        M = int(offspring_pool_factor * N)

        if selection_stage in ("both", "parent_only"):
            p_parent = safe_prob_from_fitness(parent_fitness)
        elif selection_stage == "offspring_only":
            p_parent = np.full(N, 1.0 / N)
        else:
            raise ValueError(f"Unknown selection_stage: {selection_stage}")

        parent_idx = rng.choice(N, size=M, replace=True, p=p_parent)
        offspring_genomes = genomes[parent_idx].copy()
        offspring_mu = mu[parent_idx].copy()

        # Sequence mutation.
        mut_mask = rng.random((M, n)) < offspring_mu[:, None]
        offspring_genomes ^= mut_mask

        # Modifier mutations.
        mod_mask = rng.random(M) < modifier_mut_prob
        if mod_mask.any():
            offspring_mu[mod_mask] *= np.exp(rng.normal(0.0, log_step_sd, size=mod_mask.sum()))
        offspring_mu = np.clip(offspring_mu, mu_floor, mu_cap)

        # Offspring viability/survival.
        if selection_stage in ("both", "offspring_only"):
            offspring_mismatches = mismatch_values(offspring_genomes, target, weights)
            offspring_fitness = fitness_from_mismatch(
                offspring_mismatches, fitness_kernel, n, mismatch_cost,
                logistic_mid_frac, logistic_slope, threshold_frac, threshold_epsilon,
                rank_strength,
            )
            p_offspring = safe_prob_from_fitness(offspring_fitness)
        elif selection_stage == "parent_only":
            p_offspring = np.full(M, 1.0 / M)
        else:
            raise ValueError(f"Unknown selection_stage: {selection_stage}")

        survivors = rng.choice(M, size=N, replace=True, p=p_offspring)
        genomes = offspring_genomes[survivors]
        mu = offspring_mu[survivors]

        update_target(target, rng, p_env_site, env_mode, g, episode_period, burst_prob)

    return pd.DataFrame(rows)


def _run_one(task: Dict) -> pd.DataFrame:
    return evolve_population(**task)


# -----------------------------
# Summary and plotting
# -----------------------------

def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "variant_name", "fitness_kernel", "env_mode", "weighted_sites", "selection_stage",
        "p_env_site", "mismatch_cost", "init_T", "init_U", "generation",
    ]
    required = set(group_cols) | {
        "mean_T", "mean_U", "mean_parent_mismatches", "mean_parent_fitness", "expected_env_flips"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    summary = (
        df.groupby(group_cols, as_index=False)
        .agg(
            mean_T=("mean_T", "mean"),
            mean_U=("mean_U", "mean"),
            sd_across_reps_T=("mean_T", "std"),
            mean_parent_mismatches=("mean_parent_mismatches", "mean"),
            mean_parent_fitness=("mean_parent_fitness", "mean"),
            expected_env_flips=("expected_env_flips", "mean"),
            n_reps=("mean_T", "count"),
        )
        .sort_values(group_cols, kind="stable")
        .reset_index(drop=True)
    )
    summary["se_T"] = summary["sd_across_reps_T"].fillna(0.0) / np.sqrt(summary["n_reps"])
    summary["lo_T"] = summary["mean_T"] - 1.96 * summary["se_T"]
    summary["hi_T"] = summary["mean_T"] + 1.96 * summary["se_T"]
    # Legacy aliases for old plot_panel_b.py.
    summary["lo"] = summary["lo_T"]
    summary["hi"] = summary["hi_T"]
    summary["mean_U"] = summary["mean_T"]
    return summary


def log_spaced_indices_from_x(x: np.ndarray, k: int, preserve_until: float = 10.0) -> np.ndarray:
    x = np.asarray(x)
    n = len(x)
    if k >= n:
        return np.arange(n, dtype=int)
    if k <= 1:
        return np.array([0], dtype=int)
    keep = set(np.where(x <= preserve_until)[0].tolist())
    keep.add(n - 1)
    remaining = np.where(x > preserve_until)[0]
    budget = max(0, k - len(keep))
    if budget <= 0 or len(remaining) == 0:
        return np.array(sorted(keep), dtype=int)
    z = np.log1p(x[remaining] - preserve_until)
    targets = np.linspace(z[0], z[-1], budget + 2)[1:-1]
    for t in targets:
        keep.add(int(remaining[np.argmin(np.abs(z - t))]))
    return np.array(sorted(keep), dtype=int)


def downsample_summary(summary: pd.DataFrame, max_points_per_curve: Optional[int], preserve_until: float) -> pd.DataFrame:
    if max_points_per_curve is None:
        return summary
    group_cols = [
        "variant_name", "fitness_kernel", "env_mode", "weighted_sites", "selection_stage",
        "p_env_site", "mismatch_cost", "init_T",
    ]
    pieces = []
    for _, g in summary.groupby(group_cols, sort=False):
        g = g.sort_values("generation", kind="stable").reset_index(drop=True)
        if len(g) > max_points_per_curve:
            idx = log_spaced_indices_from_x(g["generation"].to_numpy(), max_points_per_curve, preserve_until)
            pieces.append(g.iloc[idx])
        else:
            pieces.append(g)
    return pd.concat(pieces, ignore_index=True).sort_values(group_cols + ["generation"], kind="stable")


def round_numeric(df: pd.DataFrame, decimals: Optional[int]) -> pd.DataFrame:
    if decimals is None:
        return df
    out = df.copy()
    cols = out.select_dtypes(include=[np.number]).columns
    out.loc[:, cols] = out.loc[:, cols].round(decimals)
    return out


def compute_terminal(summary: pd.DataFrame) -> pd.DataFrame:
    max_g = summary["generation"].max()
    terminal_rows = summary[summary["generation"] == max_g]
    group_cols = ["variant_name", "fitness_kernel", "env_mode", "weighted_sites", "selection_stage", "p_env_site", "mismatch_cost"]
    terminal = (
        terminal_rows.groupby(group_cols, as_index=False)
        .agg(
            mean_terminal_T=("mean_T", "mean"),
            min_terminal_T=("mean_T", "min"),
            max_terminal_T=("mean_T", "max"),
            mean_terminal_parent_mismatches=("mean_parent_mismatches", "mean"),
            mean_terminal_parent_fitness=("mean_parent_fitness", "mean"),
            expected_env_flips=("expected_env_flips", "mean"),
            n_start_conditions=("init_T", "nunique"),
        )
        .sort_values(group_cols, kind="stable")
        .reset_index(drop=True)
    )
    return terminal


def plot_variant(summary: pd.DataFrame, variant_name: str, out_prefix: Path, genome_length: int, mu_floor: float) -> None:
    sub_all = summary[summary["variant_name"] == variant_name].copy()
    if sub_all.empty:
        return

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for p_env_site in sorted(sub_all["p_env_site"].unique()):
        env_label = "Static target" if p_env_site == 0 else f"Changing target p={p_env_site:g}"
        for init_T in sorted(sub_all["init_T"].unique()):
            sub = sub_all[(sub_all["p_env_site"] == p_env_site) & (sub_all["init_T"] == init_T)].sort_values("generation")
            if sub.empty:
                continue
            ax.plot(sub["generation"], sub["mean_T"], label=f"{env_label}, start={init_T:g}")
            ax.fill_between(sub["generation"], sub["lo_T"], sub["hi_T"], alpha=0.12)

    ax.axhline(genome_length * mu_floor, linestyle="--", linewidth=1, label="mutation floor")
    ax.axhline(1.0, linestyle="--", linewidth=1.5, label="T=1 reference")
    ax.set_xlabel("Generation")
    ax.set_ylabel(r"Mean genomic mutation intensity $T=n\mu$")
    ax.set_title(variant_name)
    ax.set_xscale("log")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# CLI
# -----------------------------

def parse_custom_variant(spec: str) -> Variant:
    """
    Parse a compact variant spec:
      name:fitness_kernel:env_mode:weighted_sites:selection_stage
    Example:
      mylogistic:logistic:per_site:false:both
    """
    parts = spec.split(":")
    if len(parts) != 5:
        raise ValueError("Custom variant must be name:fitness_kernel:env_mode:weighted_sites:selection_stage")
    name, kernel, env, weighted, stage = parts
    return Variant(name=name, fitness_kernel=kernel, env_mode=env,
                   weighted_sites=weighted.lower() in ("1", "true", "yes", "y"),
                   selection_stage=stage,
                   note="User-specified variant")


def make_run_tag(user_tag: Optional[str] = None) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rand = uuid.uuid4().hex[:8]
    if user_tag:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in user_tag)
        return f"{safe}_{ts}_{rand}"
    return f"{ts}_{rand}"


def write_json(path: Path, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def parse_args():
    p = argparse.ArgumentParser(
        description="Robustness runs for explicit-genome mutation-rate modifier simulation."
    )
    p.add_argument("--outdir", type=str, default="./robustness_results", help="Output directory")
    p.add_argument("--run-tag", type=str, default=None, help="Optional custom tag for filenames")
    p.add_argument("--variant-set", choices=["minimal", "extended"], default="minimal",
                   help="Predefined robustness variant set")
    p.add_argument("--custom-variant", action="append", default=[],
                   help="Add custom variant as name:fitness_kernel:env_mode:weighted_sites:selection_stage")
    p.add_argument("--only-variants", nargs="*", default=None,
                   help="Run only these variant names after building the variant list")
    p.add_argument("--write-per-variant", action="store_true",
                   help="Also write separate raw/summary/terminal files per variant for legacy processing")

    # Core parameters.
    p.add_argument("--population", type=int, default=400, help="Population size N")
    p.add_argument("--genome-length", type=int, default=80, help="Genome length n")
    p.add_argument("--generations", type=int, default=10000, help="Number of generations")
    p.add_argument("--reps", type=int, default=16, help="Replicates per condition")
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8), help="Worker processes")

    # Mutation parameters.
    p.add_argument("--starts", type=float, nargs="+", default=[0.05, 0.20, 1.50, 3.00],
                   help="Initial genomic mutation intensities T=n*mu")
    p.add_argument("--mu-floor", type=float, default=0.00125, help="Per-site mutation-rate floor")
    p.add_argument("--mu-cap", type=float, default=0.20, help="Per-site mutation-rate cap")
    p.add_argument("--modifier-mut-prob", type=float, default=0.05, help="Modifier mutation probability per offspring")
    p.add_argument("--log-step-sd", type=float, default=0.18, help="SD of multiplicative modifier step in log space")

    # Environment and selection parameters.
    p.add_argument("--env-site-probs", type=float, nargs="+", default=[0.01, 0.015, 0.02],
                   help="Per-site target-change probabilities")
    p.add_argument("--mismatch-cost", type=float, default=None,
                   help="Fixed mismatch cost. If omitted, use legacy derived cost F=54*p_env_site^0.99")
    p.add_argument("--offspring-pool-factor", type=int, default=2, help="Candidate offspring pool factor")
    p.add_argument("--logistic-mid-frac", type=float, default=0.10, help="Logistic midpoint as fraction of n")
    p.add_argument("--logistic-slope", type=float, default=0.80, help="Logistic slope")
    p.add_argument("--threshold-frac", type=float, default=0.10, help="Threshold mismatch fraction for threshold kernel")
    p.add_argument("--threshold-epsilon", type=float, default=1e-3, help="Fitness below threshold")
    p.add_argument("--rank-strength", type=float, default=4.0, help="Strength of rank-based selection")
    p.add_argument("--episode-period", type=int, default=50, help="Period for episodic target shifts")
    p.add_argument("--burst-prob", type=float, default=0.02, help="Burst probability for bursty target shifts")

    # Repro/IO.
    p.add_argument("--seed-base", type=int, default=None, help="Base seed")
    p.add_argument("--max-points-per-curve", type=int, default=150, help="Downsample points per curve in summary")
    p.add_argument("--preserve-until", type=float, default=10.0, help="Preserve dense early generations up to this value")
    p.add_argument("--round-decimals", type=int, default=4, help="Round numeric CSV columns")
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar")
    p.add_argument("--no-plots", action="store_true", help="Skip trajectory plots")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    variants = default_variants(args.variant_set) + [parse_custom_variant(v) for v in args.custom_variant]
    if args.only_variants:
        keep = set(args.only_variants)
        variants = [v for v in variants if v.name in keep]
    if not variants:
        raise ValueError("No variants selected")

    run_tag = make_run_tag(args.run_tag)
    stem = f"modifier_sim_robustness_{run_tag}"

    csv = outdir / f"{stem}.csv"
    summary_csv = outdir / f"{stem}_summary.csv"
    terminal_csv = outdir / f"{stem}_terminal.csv"
    params_json = outdir / f"{stem}_params.json"

    seed_base = args.seed_base if args.seed_base is not None else int(time.time_ns() % (2**31 - 1))

    tasks = []
    task_records = []
    for v_idx, variant in enumerate(variants):
        for p_env_site in args.env_site_probs:
            # Keep the old behavior unless fixed mismatch cost is supplied.
            if args.mismatch_cost is None:
                mismatch_cost = 54 * (p_env_site ** 0.99) if p_env_site > 0 else 0.28
            else:
                mismatch_cost = args.mismatch_cost

            for init_T in args.starts:
                for r in range(args.reps):
                    seed = (
                        seed_base
                        + 1000003 * v_idx
                        + 97 * r
                        + int(1000 * init_T)
                        + int(100000 * p_env_site)
                    )
                    task = dict(
                        N=args.population,
                        n=args.genome_length,
                        G=args.generations,
                        init_T=init_T,
                        mu_floor=args.mu_floor,
                        mu_cap=args.mu_cap,
                        modifier_mut_prob=args.modifier_mut_prob,
                        log_step_sd=args.log_step_sd,
                        mismatch_cost=mismatch_cost,
                        p_env_site=p_env_site,
                        offspring_pool_factor=args.offspring_pool_factor,
                        fitness_kernel=variant.fitness_kernel,
                        env_mode=variant.env_mode,
                        weighted_sites=variant.weighted_sites,
                        selection_stage=variant.selection_stage,
                        logistic_mid_frac=args.logistic_mid_frac,
                        logistic_slope=args.logistic_slope,
                        threshold_frac=args.threshold_frac,
                        threshold_epsilon=args.threshold_epsilon,
                        rank_strength=args.rank_strength,
                        episode_period=args.episode_period,
                        burst_prob=args.burst_prob,
                        seed=seed,
                        variant_name=variant.name,
                    )
                    tasks.append(task)
                    task_records.append({
                        "variant_name": variant.name,
                        "fitness_kernel": variant.fitness_kernel,
                        "env_mode": variant.env_mode,
                        "weighted_sites": variant.weighted_sites,
                        "selection_stage": variant.selection_stage,
                        "p_env_site": p_env_site,
                        "init_T": init_T,
                        "mismatch_cost": mismatch_cost,
                        "replicate": r,
                        "seed": seed,
                    })

    metadata = {
        "script_name": Path(__file__).name,
        "run_tag": run_tag,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed_base": seed_base,
        "cli_args": vars(args),
        "variants": [asdict(v) for v in variants],
        "n_tasks": len(tasks),
        "output_files": {
            "csv": str(csv),
            "summary_csv": str(summary_csv),
            "terminal_csv": str(terminal_csv),
            "params_json": str(params_json),
        },
        "task_records": task_records,
    }
    write_json(params_json, metadata)

    max_workers = max(1, args.workers)
    print(f"Launching {len(tasks)} simulations on {max_workers} workers")
    print(f"Variants: {', '.join(v.name for v in variants)}")
    print(f"Run tag: {run_tag}")

    dfs = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_run_one, t) for t in tasks]
        iterator: Iterable = as_completed(futures)
        if args.no_progress or tqdm is None:
            for f in iterator:
                dfs.append(f.result())
        else:
            for f in tqdm(iterator, total=len(futures), desc="Running robustness simulations"):
                dfs.append(f.result())

    raw = pd.concat(dfs, ignore_index=True)
    raw = round_numeric(raw, args.round_decimals)
    raw.to_csv(csv, index=False)

    summary_full = compute_summary(raw)
    summary = downsample_summary(summary_full, args.max_points_per_curve, args.preserve_until)
    summary = round_numeric(summary, args.round_decimals)
    summary.to_csv(summary_csv, index=False)

    terminal = compute_terminal(summary_full)
    terminal = round_numeric(terminal, args.round_decimals)
    terminal.to_csv(terminal_csv, index=False)

    if args.write_per_variant:
        for variant in variants:
            vraw = raw[raw["variant_name"] == variant.name]
            vsummary = summary[summary["variant_name"] == variant.name]
            vterminal = terminal[terminal["variant_name"] == variant.name]
            vraw.to_csv(outdir / f"{stem}_{variant.name}.csv", index=False)
            vsummary.to_csv(outdir / f"{stem}_{variant.name}_summary.csv", index=False)
            vterminal.to_csv(outdir / f"{stem}_{variant.name}_terminal.csv", index=False)

    if not args.no_plots:
        for variant in variants:
            plot_variant(summary, variant.name, outdir / f"{stem}_{variant.name}_trajectories", args.genome_length, args.mu_floor)

    metadata["output_files_exist"] = {
        "csv": csv.exists(),
        "summary_csv": summary_csv.exists(),
        "terminal_csv": terminal_csv.exists(),
        "params_json": params_json.exists(),
    }
    metadata["terminal_summary_preview"] = terminal.head(50).to_dict(orient="records")
    write_json(params_json, metadata)

    print("\nTerminal summary:")
    print(terminal.to_string(index=False))
    print(f"\nWrote {csv}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {terminal_csv}")
    print(f"Wrote {params_json}")
    if not args.no_plots:
        print(f"Wrote one PNG/PDF trajectory plot per variant in {outdir}")


if __name__ == "__main__":
    main()

