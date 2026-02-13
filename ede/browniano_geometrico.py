
import numpy as np
from .browniano import MovimentoBrowniano

class BrownianoGeometrico:
    """
    Movimento Browniano Geométrico (GBM), usado para modelar quantidades
    que não podem ser negativas (ex: precipitação acumulada, preços).
    dS = mu*S*dt + sigma*S*dW
    """
    
    def __init__(self, mu, sigma, t_max, dt, s0):
        self.mu = mu
        self.sigma = sigma
        self.t_max = t_max
        self.dt = dt
        self.s0 = s0
        self.mb = MovimentoBrowniano(t_max, dt)
        
    def simular_exato(self, num_caminhos=1):
        """Solução exata: S(t) = S0 * exp((mu - 0.5*sigma^2)t + sigma*W(t))"""
        t, w = self.mb.simular(num_caminhos)
        s = self.s0 * np.exp((self.mu - 0.5 * self.sigma**2) * t[:, None] + self.sigma * w)
        # Ajuste de dimensão para garantir compatibilidade
        if num_caminhos == 1:
            return t, s.flatten()
        return t, s
