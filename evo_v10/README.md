# NM Labs Evo10 — Standalone 4x H200 Package

Self-contained deployment package for **Evo10: Fixed Recurrent Hosts + Evolvable External Register Interface + Vector-to-Register Extension** (GPUs strictly locked to `CUDA_VISIBLE_DEVICES=4,5,6,7`).

See full implementation notes, Gate 0 proof across all 3 search hosts (`host_evo5_gen27`, `host_evo8_7c608ee3` [4,096 state preserved], `host_evo8_d17194ce`), and Vector-to-Register (`G in {256, 16, 1}`) pilot findings in `docs/evo10_implementation_notes.md` and `docs/evo10_evidence/`.

## Preflight Tests (16/16)
```bash
python -m unittest tests/test_hilbert_evolution_v10.py tests/test_evo10_vector_register.py -v
```

## Gate 0 Verification (Disposable `smoke` Worlds)
```bash
python -u scripts/run_evo10_gate0.py --out-json runs/gate0_check.json --steps 1800 --batch-size 128 --eval-n 64 --seed 4201
```

## Vector-to-Register Decomposition & Pilot (`G in {256, 16, 1}`, `struct` & `perm`)
```bash
python -u scripts/run_evo10_vreg_decomp.py --out-json runs/vreg_decomp_struct.json --layout vreg_v1_struct --steps 800 --seed 4201
python -u scripts/run_evo10_vreg_decomp.py --out-json runs/vreg_decomp_perm.json --layout vreg_v1_perm --steps 800 --seed 4201
python -u scripts/run_evo10_vreg_pilot.py --out-json runs/vreg_pilot_scalar.json --host-id host_evo8_d17194ce --addr-mode scalar_interp --steps 1800 --seed 4201
python -u scripts/run_evo10_vreg_pilot.py --out-json runs/vreg_pilot_hier64x64.json --host-id host_evo8_d17194ce --addr-mode hier64x64 --skip-bsp --steps 1800 --seed 4201
```

## Production 4x H200 Launch (Hold Until Astra Review Clears)
```bash
# Step 1: Discovery only (DEFAULT -- freezes transfer_manifest.json and pauses BEFORE reserved TEST!)
bash start_evo_v10.sh runs/h200_evo10_interface 1800 3600 2 discovery
bash watch_evo_v10.sh runs/h200_evo10_interface 30

# Step 2 (ONLY AFTER auditing frozen transfer_manifest.json): Explicit verified transfer release
# bash start_evo_v10.sh runs/h200_evo10_interface 1800 3600 2 transfer
```
