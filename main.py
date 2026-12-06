import sys
import argparse
import numpy as np
from pathlib import Path

from config import ProjectConfig 
from plotting import plot_convergence, plot_testing, potential_plots, exact_production, exact_testing

FIGURE_PATH = Path('doc/figures')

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

def relax(V: np.ndarray, tol: float, max_iter: int = 1_000_000) -> tuple[np.ndarray, int, list]:
    V = V.copy()
    history = []
    for i in range(max_iter):
        old = V[1:-1, 1:-1].copy()
        V[1:-1, 1:-1] = 0.25 * (V[:-2, 1:-1] + V[2:, 1: -1] + V[1:-1, :-2] + V[1:-1, 2:]) 
        rms = np.sqrt(np.mean((V[1:-1, 1:-1] - old) ** 2)) 
        history.append(rms)
        if rms < tol: 
            return V, i + 1, history
    raise RuntimeError("Relaxation never converged :(")

def testing_potential(**kw) -> tuple[np.ndarray, np.ndarray, int, list]:
    cfg = ProjectConfig.testing_config(**kw)
    s,V = setup_grid(cfg)
    V, iterations, history = relax(V, cfg.tol)
    return s, V, iterations, history
    
def production_potential(**kw) -> tuple[np.ndarray, np.ndarray, int, list]:
    cfg = ProjectConfig.production_config(**kw)
    s,V = setup_grid(cfg)
    V, iterations, history = relax(V, cfg.tol)
    return s, V, iterations, history

def main(**kw):
    FIGURE_PATH.mkdir(parents=True, exist_ok=True)
    L = ProjectConfig(**kw).L

    s_test, V_test, iter_test, history_test = testing_potential(**kw)
    s_prod, V_prod, iter_prod, history_prod = production_potential(**kw)

    V_test_exact = exact_testing(s_test, L)
    V_prod_exact = exact_production(s_prod, L)

    plot_testing(s_test, V_test, V_test_exact, L, FIGURE_PATH / 'testing.pdf')

    v_test = max(np.abs(V_test).max(), np.abs(V_test_exact).max())
    v_prod = max(np.abs(V_prod).max(), np.abs(V_prod_exact).max())

    potential_plots(s_test, V_test, L, 'Testing: numerical', FIGURE_PATH / 'potential_testing.pdf', v_test)
    potential_plots(s_test, V_test_exact, L, 'Testing: exact', FIGURE_PATH / 'exact_testing.pdf', v_test)

    potential_plots(s_prod, V_prod, L, 'Production: numerical', FIGURE_PATH / 'potential_production.pdf', v_prod)
    potential_plots(s_prod, V_prod_exact, L, 'Production: exact', FIGURE_PATH / 'exact_production.pdf', v_prod)

    histories = {N: testing_potential(**{**kw, 'N': N})[3] for N in (25, 50, 100)}
    plot_convergence(histories, FIGURE_PATH / 'convergence.pdf')

    print(f'testing:    {iter_test} iterations, max error {np.abs(V_test - V_test_exact).max():.2e}')
    print(f'production: {iter_prod} iterations, max error {np.abs(V_prod - V_prod_exact).max():.2e}')
    return 0

if __name__ == '__main__':
    sys.exit(main(**parse_args()))
