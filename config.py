from dataclasses import dataclass
from typing import Callable
import numpy as np

# Boundary Condition
BC = Callable[[np.ndarray, float], np.ndarray]

def zero(s, L): return np.zeros_like(s)
def one(s, L):  return np.ones_like(s)
def production_bd_x(s, L): return 2 * np.sin(2 * np.pi * s / L)  
def production_bd_y(s, L): return np.sin(4 * np.pi * s / L)     

@dataclass(frozen=True)
class ProjectConfig:
    L: float = 100
    N: int = 100
    tol: float = 1e-7
    top: BC = zero
    bottom: BC = zero
    left: BC = zero
    right: BC = zero

    @property
    def h(self) -> float:
        return self.L / self.N

    @classmethod
    def testing_config(cls, **kw):
        return cls(top=one, **kw)

    @classmethod
    def production_config(cls, **kw):
        return cls(top=production_bd_x, bottom=production_bd_x,
                   left=production_bd_y, right=production_bd_y, **kw)
