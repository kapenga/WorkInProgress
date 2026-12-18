# HilbertDelta Evolution v3 — Open-Topology EvoArch, Metabolic Fitness & 7-Species Survival

Upgrades HilbertDelta Neuroevolution from searching *inside* a fixed `v30-RTW` skeleton to **genuinely open-topology architectural invention** (`> 10^11` pure-`O(1)` architectures), guided by an **auto-calibrated metabolic cost penalty** (parameters, recurrent state floats, and wall-clock GPU speed) and **7 protected species niches**.

Zero attention heads, zero KV cache, zero sequence-growing buffers, **zero legacy module dependencies** (4 standalone Python scripts), ordinary next-token cross-entropy on the 9-task, 3-axis cognitive arena (`V = 64, T = 64`).

---

## 1. Open-Topology Genome (`GenomeV3`)

| Dimension | Genes | Alternatives |
|---|---|---|
| **Multi-Vector State** | `n_vectors`, `vec_dim`, `vector_coupling`, `slow_frac` | `1..4` cooperative Hilbert vectors × `{64, 128, 256}` floats (`128..512` main floats); `independent`, `ring_cascade`, `all_to_all_gate`; Slow ratio `{25%, 50%, 75%}` |
| **Temporary Copy / Scratchpad** | `stash_mode` | `none`, `prev_delta` ($\Delta_{t-1}$), `gated_clipboard` (learned-gate temporary snapshot copy), `shadow_undo` (reference copy + differentiable rollback gate) |
| **Asymmetric Brain Shape** | `d_read`, `layers`, `units`, `width_profile` | `d_read` $\in \{64,96,128,160\}$; `1..4` layers; `192..640` hidden units; `uniform`, `front_heavy`, `back_heavy`, `diamond`, `bottleneck` |
| **Multi-Reader & Micro-Ponder** | `read_op`, `n_queries`, `query_op_1`, `query_op_2`, `think_ticks` | `1` or `2` multi-hop queries with **independent** query algebras; `1` or `2` internal thinking ticks per token |
| **Multi-Writer & Physics** | `writer_mode`, `write_rule_1`, `write_rule_2`, `bind_op`, `write_gain` | `single`, `dual_reflex` (System-1 Reflex → $\Delta_1$ → Think → System-2 Reflect), `dual_parallel` (two heterogeneous far-side writers blended per coordinate); 5 write rules × 5 binders × 3 importance gains |

---

## 2. Auto-Calibrated Metabolic-Cost Fitness & 7 Species Niches

Rather than artificially freezing all candidates to identical size, evolution charges a scale-invariant **metabolic cost** calibrated automatically to the measured `v30-RTW` baseline $(P_{\text{ref}}, S_{\text{ref}}, V_{\text{ref}})$ on the exact GPU running the search:

$$\text{penalty} = \mathrm{clamp}\!\left(0.015\log_2\!\frac{P}{P_{\text{ref}}} + 0.015\log_2\!\frac{S_{\text{total}}}{S_{\text{ref}}} + 0.025\log_2\!\frac{V_{\text{ref}}}{V},\; -0.025,\; +0.25\right)$$

$$\text{fitness} = \text{raw\_overall} - \text{penalty}$$

- Doubling parameters costs `-1.5 pp`; doubling recurrent state floats costs `-1.5 pp`; halving speed costs `-2.5 pp`.
- The efficiency bonus for shrinking is capped at `+2.5 pp` so tiny under-powered models can never outscore competent brains.

**7 Surviving Species Niches** (`species_archive.json`):
1. `generalist` — highest metabolic-adjusted `fitness`
2. `raw_iq` — highest unpenalized `raw_overall` (lets bold larger breakthroughs survive & donate innovations via cross-species crossover!)
3. `reasoning` — best Reasoning axis (`bool_switch`, `bool_majority`, `bool_xor`, `prog_exec`, `timeseries`)
4. `memory` — best Memory axis (`brackets`, `repeat_stab`, `task_switch`)
5. `adaptability` — best Adaptability axis (`rule_change`, `contradiction`, `entity_reassign`)
6. `speed` — fastest competent architecture (`raw_overall >= 0.88 * best_raw_overall`)
7. `novelty` — highest-fitness radical explorer in the top half of structural+math distance from `generalist`

Optional two-stage promotion (`--deep-steps`) trains surviving species champions longer so slow-blooming multi-vector / clipboard architectures get a fair shot to self-organize.

---

## 3. First 10-Founder GPU Showdown (Ubuntu RTX 5000 Ada, `1,200` Steps / `9.8M` Tokens, Seed `2201`)

All 10 diverse topologies ran in CUDA Graphs (`11m 13s` total, `100%` stable, `prefix_leak = 0.0`, `grad_err < 1e-3`, `max|Psi| <= 3.00`). **Four brand-new open-topology families immediately beat `v30-RTW` on BOTH raw score AND net metabolic fitness in Generation 0:**

| Rank | Founder Topology | Net Fit | Raw OVR | Meta Pen | Params | State | tok/s | Reasoning (`Sw/Mj/XR/Pr/TS`) | Memory (`Br/Rp/TSw`) | Adaptability (`RC/Cn/ER`) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **1** | **`2×256` ring cascade + `prev_delta` + `think_ticks=2`** | **42.39%** | **49.26%** | `+6.86` | 871K | 1024 | 111k | 41.9 (`65.5/68.1/58.2/11.3/50.6`) | **51.1** (`80.8/19.9/52.5`) | **54.7** (`55.8/55.1/53.3`) |
| **2** | **`1×256` 2-Hop Query + Dual Parallel (`ema+delta`) + `circ_shift`** | **42.26%** | **44.42%** | `+2.16` | 482K | **256** | 125k | 38.6 (`61.9/62.7/62.6/9.9/43.5`) | 45.2 (`74.7/19.3/41.5`) | 49.5 (`56.9/53.2/38.3`) |
| **3** | **`1×256` `shadow_undo` + `surprise_gate` + `einstein`** | **40.93%** | **43.69%** | `+2.75` | 432K | 512 | 151k | **42.2** (`68.8/71.4/59.1/9.1/51.0`) | 38.7 (`68.7/19.2/28.2`) | 50.2 (`60.2/56.6/33.6`) |
| **4** | **`1×256` `gated_clipboard` + `front_heavy`** | **40.03%** | **42.27%** | `+2.25` | 407K | 512 | 167k | 39.8 (`63.4/63.8/62.1/9.9/46.3`) | 38.2 (`67.3/17.3/30.0`) | 48.9 (`58.1/53.8/34.6`) |
| 5 | Baseline `v30-RTW` (`1×256, Q1, single, ema+einstein`) | 39.31% | 39.31% | `0.00` | 358K | 256 | 190k | 37.9 (`62.5/63.0/62.5/8.1/43.0`) | 33.3 (`67.6/13.1/19.2`) | 46.7 (`56.6/53.9/29.6`) |
| 6 | `1×256` `complex_rot` + `dual_gate` + `back_heavy` | 37.01% | 38.39% | `+1.38` | 364K | 256 | 131k | 36.7 (`62.2/62.4/63.7/7.2/41.2`) | 32.8 (`66.3/15.2/17.0`) | 45.2 (`56.0/53.0/26.7`) |
| 7 | `2×128` ring cascade (`75%` Slow, lowest `10.2%` stale!) | 36.83% | 37.21% | `+0.38` | 352K | 256 | 170k | 34.0 (`62.2/62.4/62.1/6.7/33.2`) | 31.8 (`67.3/12.9/15.3`) | 45.8 (`56.8/52.4/28.1`) |
| 8 | `1×256` `dual_reflex` (`ema + surprise_gate`) | 36.58% | 38.18% | `+1.60` | 514K | 256 | 152k | 36.7 (`62.0/62.5/63.1/9.6/38.1`) | 31.2 (`59.5/13.2/20.9`) | 46.6 (`56.0/52.4/31.4`) |
| 9 | `4×64` Quad Specialist + `front_heavy` + `Q2` (**#1 XOR `64.0%`**) | 32.39% | 34.01% | `+1.62` | 407K | 256 | 131k | 32.7 (`61.9/61.9/64.0/6.3/29.2`) | 26.4 (`52.5/13.5/13.2`) | 42.9 (`56.0/53.3/19.5`) |
| 10 | `1×128` Speed Demon (`1L, bind=none`) | 31.86% | 29.36% | `-2.50` | 147K | 128 | **292k** | 31.1 (`61.5/61.3/62.5/4.4/27.1`) | 16.4 (`23.5/12.8/12.8`) | 40.6 (`55.2/52.9/13.8`) |

---

## 4. Quickstart on the 4× H200 Server (Locked to GPUs `4,5,6,7`)

Extract `artifacts/hilbert_evolution_v3.zip` into any clean folder (requires only Python + CUDA PyTorch + NumPy — zero external repo dependencies!):

```bash
export CUDA_VISIBLE_DEVICES=4,5,6,7

# 1. Verify all 5 unit tests
python3 -m unittest tests/test_hilbert_evolution_v3.py -v

# 2. Launch 10-gen 4x H200 Open-Topology Evolution (16 pop, 7 species, 3 seeds, 2K->4K deep promotion, 4 fresh confirm seeds)
nohup bash scripts/run_h200_evo_v3.sh runs/h200_evoarch_v3 evolution > evo_v3.log 2>&1 < /dev/null &

# 3. Matched-budget random search control
nohup bash scripts/run_h200_evo_v3.sh runs/h200_random_v3 random > rand_v3.log 2>&1 < /dev/null &
```
