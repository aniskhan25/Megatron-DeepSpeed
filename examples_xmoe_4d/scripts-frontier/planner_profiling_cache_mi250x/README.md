# Planner profiles measured on Frontier (AMD MI250X)

The ELM-PP planner reads per-layer forward times from JSON files in
`planner_profiling_cache/` (one file per model shape and micro-batch size). This
folder holds the files measured on Frontier, one node of 8 MI250X GCDs:

| File prefix                        | Models in `utils/model_registry.py` | Micro-batch sizes |
|------------------------------------|-------------------------------------|-------------------|
| `N1_n8_d2048_e64_f1408_k6_s2048`   | 10B                                 | 1 to 10           |
| `N1_n8_d5120_e128_f1536_k6_s4096`  | 21B, 25B, 50B, 63B                  | 1 to 10           |
| `N1_n8_d7168_e256_f2048_k8_s4096`  | 173B                                | 1 to 8            |
| `N1_n8_d7168_e256_f2560_k8_s4096`  | 537B                                | 1 to 7            |
| `N1_n8_d7168_e512_f2560_k8_s4096`  | 1T                                  | 1 to 4, 7, 8      |

The file name keys the shape (hidden size `d`, experts `e`, expert hidden size `f`,
top-k `k`, sequence length `s`) but not the depth, so one file serves every depth
of a family.

To plan on Frontier with these timings, copy them to the folder the launchers read:

```bash
cd examples_xmoe_4d/scripts-frontier
cp -r planner_profiling_cache_mi250x planner_profiling_cache
```

On any other GPU these timings are wrong for the planner. Measure new ones with
`run_exp_training.sh profiling_cache X-MoE-4D` (in `scripts/` for torchrun, in
`scripts-frontier/` for Slurm); the run writes its files to `planner_profiling_cache/`.
