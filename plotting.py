import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
from pathlib import Path

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600']

def exact_testing(s: np.ndarray, L: float, n_max: int = 199) -> np.ndarray:
    X, Y = np.meshgrid(s, s)
    V = np.zeros_like(X, dtype=float)
    for n in range(1, n_max + 1, 2):
        k = n * np.pi
        ratio = np.exp(k * (Y / L - 1)) * (1 - np.exp(-2 * k * Y / L)) / (1 - np.exp(-2 * k))
        V += 4 / k * np.sin(k * X / L) * ratio
    return V

def exact_production(s: np.ndarray, L: float) -> np.ndarray:
    X, Y = np.meshgrid(s, s)
    k1, k2 = 2 * np.pi / L, 4 * np.pi / L
    return (2 * np.sin(k1 * X) * np.cosh(k1 * (Y - L / 2)) / np.cosh(k1 * L / 2)
            + np.sin(k2 * Y) * np.cosh(k2 * (X - L / 2)) / np.cosh(k2 * L / 2))

def plot_testing(s, V, V_exact, L, path: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    ext = (0, L, 0, L)
    im = a.imshow(V, origin='lower', extent=ext, cmap='Blues', vmin=0, vmax=1)
    a.contour(s, s, V, levels=np.linspace(0.1, 0.9, 9), colors='k', linewidths=0.6)
    fig.colorbar(im, ax=a, label='$V$')
    err = np.abs(V - V_exact) + 1e-16
    im = b.imshow(err, origin='lower', extent=ext, cmap='Blues', norm=LogNorm(1e-6, err.max()))
    fig.colorbar(im, ax=b, label='$|V - V_{exact}|$')
    for ax, t in [(a, 'Numerical solution'), (b, 'Absolute error')]:
        ax.set(xlabel='$x$', ylabel='$y$', title=t)
    fig.savefig(path)

def plot_convergence(histories: dict, path: Path):
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for c, (N, hist) in zip(SERIES, histories.items()):
        ax.semilogy(hist, color=c, lw=2, label=f'N = {N}')
        ax.annotate(f'N = {N}', (len(hist) - 1, hist[-1]), color='k',
                    xytext=(4, 0), textcoords='offset points', va='center')
    ax.set(xlabel='Iteration', ylabel='RMS change')
    ax.legend(frameon=False)
    ax.grid(True, which='major', alpha=0.25)
    fig.savefig(path)

def _potential_style(V: np.ndarray, v_max: float | None):
    signed = V.min() < 0
    if v_max is None:
        v_max = np.abs(V).max()
    cmap = 'RdBu_r' if signed else 'Blues'
    norm = Normalize(-v_max, v_max) if signed else Normalize(0, v_max)
    return cmap, norm

def potential_surface(s: np.ndarray, V: np.ndarray, title: str, path: Path,
                      v_max: float | None = None) -> None:
    cmap, norm = _potential_style(V, v_max)
    X, Y = np.meshgrid(s, s)
    stride = max(1, len(s) // 80)

    fig = plt.figure(figsize=(6.5, 5), constrained_layout=True)
    ax = fig.add_subplot(projection='3d')
    surf = ax.plot_surface(X, Y, V, cmap=cmap, norm=norm, rstride=stride, cstride=stride,
                           linewidth=0, antialiased=True)
    ax.set(xlabel='$x$', ylabel='$y$', zlabel='$V$', title=title, zlim=(norm.vmin, norm.vmax))
    ax.view_init(elev=28, azim=-125)
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.08, label='$V$')
    fig.savefig(path)
    plt.close(fig)

def potential_heatmap(s: np.ndarray, V: np.ndarray, L: float, title: str, path: Path,
                      v_max: float | None = None) -> None:
    cmap, norm = _potential_style(V, v_max)

    fig, ax = plt.subplots(figsize=(5.5, 4.6), constrained_layout=True)
    im = ax.imshow(V, origin='lower', extent=(0, L, 0, L), cmap=cmap, norm=norm)
    ax.set(xlabel='$x$', ylabel='$y$', title=title, aspect='equal')
    fig.colorbar(im, ax=ax, label='$V$')
    fig.savefig(path)
    plt.close(fig)

def potential_plots(s: np.ndarray, V: np.ndarray, L: float, title: str, path: Path,
                    v_max: float | None = None) -> None:
    path = Path(path)
    potential_surface(s, V, title, path.with_name(f'{path.stem}_surface{path.suffix}'), v_max)
    potential_heatmap(s, V, L, title, path.with_name(f'{path.stem}_heatmap{path.suffix}'), v_max)
