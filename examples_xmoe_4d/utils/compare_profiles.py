"""Compare two planner profile caches, e.g. LUMI against the Frontier files shipped with the repo.

    python ../utils/compare_profiles.py ../scripts-frontier/planner_profiling_cache_mi250x planner_profiling_cache

Prints, for every profile present in both, each per-layer forward time and the ratio new / reference. Both
systems have the same GCD, so ratios far from 1 point at the software stack (ROCm, RCCL, Triton) or the node
setup rather than the hardware.
"""
import json
import sys
from pathlib import Path

KEYS = ["fwd_gemm_time_per_layer", "fwd_comm_time_per_layer", "avg_experts_per_layer",
        "avg_1st_a2a_per_layer", "avg_2nd_a2a_per_layer", "avg_qkv_gemm", "avg_attn_gemm", "avg_out_gemm"]
SHORT = ["gemm", "comm", "experts", "a2a1", "a2a2", "qkv", "attn", "out"]


def main(ref_dir, new_dir):
    ref = {p.name: json.loads(p.read_text()) for p in Path(ref_dir).glob("*_profile.json")}
    new = {p.name: json.loads(p.read_text()) for p in Path(new_dir).glob("*_profile.json")}
    common = sorted(ref.keys() & new.keys(), key=lambda n: (n.split("_b")[0], int(n.split("_b")[-1].split("_")[0])))
    if not common:
        sys.exit(f"no profile is present in both {ref_dir} and {new_dir}")

    print(f"ratio = {Path(new_dir).name} / {Path(ref_dir).name}; times in ms per layer (new)")
    print(f"{'profile':<44}" + "".join(f"{s:>15}" for s in SHORT))
    ratios = {k: [] for k in KEYS}
    for name in common:
        cells = []
        for k in KEYS:
            r, n = ref[name].get(k), new[name].get(k)
            if r and n is not None:
                ratios[k].append(n / r)
                cells.append(f"{n:8.2f} x{n / r:4.2f}")
            else:
                cells.append(f"{'-':>15}")
        print(f"{name.replace('_profile.json', ''):<44}" + "".join(f"{c:>15}" for c in cells))
    print(f"{'geometric mean ratio':<44}" + "".join(
        f"{'x%.2f' % (_gmean(ratios[k])) if ratios[k] else '-':>15}" for k in KEYS))
    only = sorted(ref.keys() ^ new.keys())
    if only:
        print(f"\n{len(only)} profile(s) in only one of the two caches, e.g. {only[0]}")


def _gmean(xs):
    p = 1.0
    for x in xs:
        p *= x
    return p ** (1 / len(xs))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
