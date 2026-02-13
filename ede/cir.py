
import numpy as np

class ProcessoCIR:
    """
    Modelo Cox-Ingersoll-Ross (CIR).
    dr = a(b - r)dt + sigma * sqrt(r) * dW
    Garante que a variável permaneça não-negativa. Útil para volatilidade.
    """
    def __init__(self, a, b, sigma, t_max, dt, r0):
        self.a = a         # Velocidade de ajuste
        self.b = b         # Média de longo prazo
        self.sigma = sigma # Volatilidade da volatilidade
        self.t_max = t_max
        self.dt = dt
        self.r0 = r0
        
    def simular(self, num_caminhos=1):
        n = int(self.t_max / self.dt)
        r = np.zeros((n + 1, num_caminhos))
        r[0] = self.r0
        t = np.linspace(0, self.t_max, n + 1)
        
        for i in range(n):
            dr = self.a * (self.b - r[i]) * self.dt + \
                 self.sigma * np.sqrt(np.maximum(r[i], 0)) * np.sqrt(self.dt) * np.random.normal(size=num_caminhos)
            r[i+1] = np.maximum(r[i] + dr, 0) # Garante não-negatividade
            
        return t, r
