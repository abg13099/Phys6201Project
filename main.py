import sys
import argparse
import numpy as np

from config import ProjectConfig 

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
            return V, i, history
    raise RuntimeError("Relaxation never converged :(")

def testing_potential(**kw) -> tuple[np.ndarray, int, list]:
    cfg = ProjectConfig.testing_config(**kw)
    s,V = setup_grid(cfg)
    V, iterations, history = relax(V, cfg.tol)
    return V, iterations, history
    
def production_potential(**kw) -> tuple[np.ndarray, int, list]:
    cfg = ProjectConfig.production_config(**kw)
    s,V = setup_grid(cfg)
    V, iterations, history = relax(V, cfg.tol)
    return V, iterations, history

def main(**kw):
    V_test, iter_test, history_test = testing_potential(**kw)
    V_prod, iter_prod, history_prod = production_potential(**kw)
    return 0

if __name__ == '__main__':
    sys.exit(main(**parse_args()))
