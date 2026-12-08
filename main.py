import sys
import csv
import time
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from config import ProjectConfig 
from plotting import plot_convergence, plot_error, potential_plots, exact_production, exact_testing

FIGURE_PATH = Path('doc/figures')
RESULTS_PATH = Path('results')

def parse_args() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument('--L', type=float)
    p.add_argument('--N', type=int)
    p.add_argument('--tol', type=float)
    args = vars(p.parse_args())
    return {k: v for k, v in args.items() if v is not None}

def setup_grid(cfg: ProjectConfig) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0, cfg.L, cfg.N + 1)
    V = np.zeros((cfg.N + 1, cfg. N + 1))
    V[0, :]  = cfg.bottom(s, cfg.L)
    V[-1, :] = cfg.top(s, cfg.L)
    V[:, 0]  = cfg.left(s, cfg.L)
    V[:, -1] = cfg.right(s, cfg.L)
    return s, V

def relax(V: np.ndarray, tol: float, max_iter: int = 1_000_000,
          desc: str = 'relax') -> tuple[np.ndarray, int, list]:
    V = V.copy()
    history = []
    with tqdm(total=100, desc=desc, leave=False,
              bar_format='{desc}: {percentage:3.0f}%|{bar}|{postfix}') as bar:
        for i in range(max_iter):
            old = V[1:-1, 1:-1].copy()
            V[1:-1, 1:-1] = 0.25 * (V[:-2, 1:-1] + V[2:, 1: -1] + V[1:-1, :-2] + V[1:-1, 2:]) 
            rms = np.sqrt(np.mean((V[1:-1, 1:-1] - old) ** 2)) 
            history.append(rms)
            if rms < tol: 
                return V, i + 1, history
            if i % 200 == 0:                      
                frac = np.log(history[0] / rms) / np.log(history[0] / tol)
                bar.n = int(100 * min(max(frac, 0.0), 1.0))
                bar.set_postfix_str(f'iter {i + 1}, rms {rms:.1e}')
    raise RuntimeError("Relaxation never converged :(")

def testing_potential(desc: str = 'testing', **kw) -> tuple[np.ndarray, np.ndarray, int, list]:
    cfg = ProjectConfig.testing_config(**kw)
    s,V = setup_grid(cfg)
    V, iterations, history = relax(V, cfg.tol, desc=desc)
    return s, V, iterations, history
    
def production_potential(desc: str = 'production', **kw) -> tuple[np.ndarray, np.ndarray, int, list]:
    cfg = ProjectConfig.production_config(**kw)
    s,V = setup_grid(cfg)
    V, iterations, history = relax(V, cfg.tol, desc=desc)
    return s, V, iterations, history

CONVERGENCE_NS = (25, 50, 100, 200)

def scan_row(N: int, tol: float, s, V, iters: int, runtime: float, L: float) -> dict:
    err = V - exact_testing(s, L)
    mid = slice(round(0.2 * N), round(0.8 * N) + 1)
    return {'N': N, 'tol': tol, 'iterations': iters, 'runtime_s': runtime,
            'max_err': np.abs(err).max(),
            'max_err_mid': np.abs(err[mid, mid]).max(),
            'rms_err_mid': np.sqrt(np.mean(err[mid, mid] ** 2))}

def save_scan(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def main(**kw):
    FIGURE_PATH.mkdir(parents=True, exist_ok=True)
    L = ProjectConfig(**kw).L

    n_steps = 9 + len(CONVERGENCE_NS) + 1
    with tqdm(total=n_steps, desc='main', unit='step') as steps:
        def stage(label: str):
            steps.set_description(label)
            steps.update(1)

        steps.set_description('testing phase')
        s_test, V_test, iter_test, history_test = testing_potential(**kw)
        stage('production phase')
        s_prod, V_prod, iter_prod, history_prod = production_potential(**kw)
        stage('exact solutions')

        V_test_exact = exact_testing(s_test, L)
        V_prod_exact = exact_production(s_prod, L)
        stage('plotting testing error')

        plot_error(s_test, V_test, V_test_exact, L, FIGURE_PATH / 'testing.pdf')
        stage('plotting production error')
        plot_error(s_prod, V_prod, V_prod_exact, L, FIGURE_PATH / 'production_error.pdf')
        stage('plotting potentials')

        v_test = max(np.abs(V_test).max(), np.abs(V_test_exact).max())
        v_prod = max(np.abs(V_prod).max(), np.abs(V_prod_exact).max())

        potential_plots(s_test, V_test, L, 'Testing: numerical', FIGURE_PATH / 'potential_testing.pdf', v_test)
        stage('plotting potentials')
        potential_plots(s_test, V_test_exact, L, 'Testing: exact', FIGURE_PATH / 'exact_testing.pdf', v_test)
        stage('plotting potentials')

        potential_plots(s_prod, V_prod, L, 'Production: numerical', FIGURE_PATH / 'potential_production.pdf', v_prod)
        stage('plotting potentials')
        potential_plots(s_prod, V_prod_exact, L, 'Production: exact', FIGURE_PATH / 'exact_production.pdf', v_prod)
        stage('convergence runs')

        histories, scan = {}, []
        tol = ProjectConfig(**kw).tol
        for N in CONVERGENCE_NS:
            t0 = time.perf_counter()
            s, V, iters, hist = testing_potential(desc=f'testing N={N}', **{**kw, 'N': N})
            runtime = time.perf_counter() - t0
            histories[N] = hist
            scan.append(scan_row(N, tol, s, V, iters, runtime, L))
            stage('convergence runs')
        save_scan(scan, RESULTS_PATH / 'scan.csv')
        steps.set_description('plotting convergence')
        plot_convergence(histories, FIGURE_PATH / 'convergence.pdf')
        stage('done')

    print(f'testing:    {iter_test} iterations, max error {np.abs(V_test - V_test_exact).max():.2e}')
    print(f'production: {iter_prod} iterations, max error {np.abs(V_prod - V_prod_exact).max():.2e}')
    print(f'\n{"N":>5} {"iters":>8} {"time(s)":>8} {"max err":>9} {"max mid":>9} {"rms mid":>9}')
    for r in scan:
        print(f'{r["N"]:>5} {r["iterations"]:>8} {r["runtime_s"]:>8.2f} '
              f'{r["max_err"]:>9.2e} {r["max_err_mid"]:>9.2e} {r["rms_err_mid"]:>9.2e}')
    return 0

if __name__ == '__main__':
    sys.exit(main(**parse_args()))
