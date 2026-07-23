# AGENTS.md

## Project

Research code reproducing Beygi et al. (IEEE TSP 2018) on robust channel estimation. Three algorithms: **PLAN** (baseline), **PLAN+HOMT** (`siluD01.py`), **SDH** (`siluD03.py`). All run via unified entry point `run_experiment.py`.

## Must run from

```bash
cd Robust_Channel_Estimation
python run_experiment.py --scenario fixed --snr-db 10 --mc 3 --algo all
```

All scripts in `Robust_Channel_Estimation/` must be executed from that directory. The `sys.path.insert(0, ...)` hack in `run_experiment.py` expects CWD to be `Robust_Channel_Estimation/`.

## Key CLI

```
python run_experiment.py --scenario {fixed,random} --snr-db FLOAT --mc INT --algo {plan,homt,sdh,all} [--pilot {bpsk,qpsk,gaussian}] [--outlier {none,fixed,adaptive}] [--fs INT]
```

## SDP solver parameters (module-level, tunable)

- `SCS_EPS = 1e-6`, `SCS_MAX_ITERS = 5000`, `SDP_TIMEOUT = 30`
- **Exception**: HOMT internal SDP in `siluD01.py` hardcodes `eps=1e-8 / max_iters=20000` — not affected by the globals above.

## Architecture

- `channel.py` — core simulation (channel, Toeplitz pilot, leakage matrix)
- `config.py` — shared params (fs=4, T=8, paths, m0, H_true). Importing it evaluates `leakage_channel_matrix` at module level.
- `sdp_utils.py` — shared `_toeplitz_constraints()` and `finalize_for_downstream()` extracted from duplicates in siluD01/siluD03.
- `run_experiment.py` — unified experiment framework
- `Robust_Low-Rank_Matrix_Recover/` — standalone library (HOAT/HOMT), imported but not modified

## Output

Results saved to `data/experiments/exp_{scenario}_snr{XX}_mc{N}_{algo}_{pilot}[_outlier_{mode}].npy`. Old `data/*.npy` files are historical pipeline artifacts — do not delete.

## Gotchas

1. **CWD matters**: All scripts must run from `Robust_Channel_Estimation/`.
2. **config.py imports**: Importing it triggers `leakage_channel_matrix()` (fast, ~0.1s).
3. **`__main__` guards**: All scripts have them — safe to import without side effects.
4. **SIGALRM timeout**: `SDP_TIMEOUT` uses `signal.SIGALRM` — no-op on Windows (has `hasattr` guard).
5. **SDH ip tuning**: Clean data → `ip=5.0`; outlier data → `ip=2.5` (hardcoded in `run_single_trial`).
6. **Background runs**: Set `PYTHONUNBUFFERED=1`.
7. **Dependencies**: numpy, scipy, cvxpy, matplotlib, opencv-python, scikit-image, pandas. Conda/venv recommended.
