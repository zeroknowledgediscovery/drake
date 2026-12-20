# Robustness experiments for mutation-rate modifier evolution

The `simulate_rate_evolution_robustness.py` script extends the baseline modifier simulation to alternative viability kernels, weighted mismatch models, and target dynamics. Install numpy, pandas, matplotlib and optionally tqdm. Run from this directory:

```sh
python simulate_rate_evolution_robustness.py \
  --variant-set minimal \
  --env-site-probs 0.01 0.015 0.02 \
  --starts 0.05 0.20 1.50 3.00 \
  --population 400 --genome-length 80 --generations 10000 \
  --reps 16 --workers 8 --outdir robustness_results \
  --run-tag robustness --write-per-variant
```

The baseline exponential-kernel aggregate trajectory and terminal summary from the previous robustness run are included in `robustness_results/`. Large raw trajectories and incomplete temporary artifacts are not mirrored here. This script can generate the remaining variant outputs; the archived baseline results are not a complete archive of every robustness variant.
