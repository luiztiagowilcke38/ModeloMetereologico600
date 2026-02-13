
import numpy as np

class HestonModel:
    """
    Modelo de Volatilidade Estocástica de Heston.
    dS = mu*S*dt + sqrt(v)*S*dW1
    dv = kappa*(theta - v)*dt + sigma*sqrt(v)*dW2
    Correlação(dW1, dW2) = rho
    """
    
    def __init__(self, mu, kappa, theta, sigma, rho, t_max, dt, s0, v0):
        self.mu = mu
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.t_max = t_max
        self.dt = dt
        self.s0 = s0
        self.v0 = v0
        
    def simular(self, num_caminhos=1):
        n = int(self.t_max / self.dt)
        t = np.linspace(0, self.t_max, n + 1)
        
        s = np.zeros((n + 1, num_caminhos))
        v = np.zeros((n + 1, num_caminhos))
        
        s[0] = self.s0
        v[0] = self.v0
        
        sqrt_dt = np.sqrt(self.dt)
        
        for i in range(n):
            # Gerar variáveis correlacionadas
            z1 = np.random.normal(0, 1, num_caminhos)
            z2 = self.rho * z1 + np.sqrt(1 - self.rho**2) * np.random.normal(0, 1, num_caminhos)
            
            dw1 = z1 * sqrt_dt
            dw2 = z2 * sqrt_dt
            
            # Atualizar volatilidade (CIR process - garante não-negatividade com reflexão ou truncamento)
            # Usando 'full truncation' scheme para estabilidade
            v_curr = np.maximum(v[i], 0)
            dv = self.kappa * (self.theta - v_curr) * self.dt + self.sigma * np.sqrt(v_curr) * dw2
            v[i+1] = math_protection(v[i] + dv)
            
            # Atualizar preço/ativo
            ds = self.mu * s[i] * self.dt + np.sqrt(v_curr) * s[i] * dw1
            s[i+1] = s[i] + ds
            
        return t, s, v

def math_protection(val):
    """Garante valores positivos para volatilidade."""
    return np.maximum(val, 1e-6)
