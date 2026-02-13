
import numpy as np

class OrnsteinUhlenbeck:
    """
    Processo de Reversão à Média (Ornstein-Uhlenbeck).
    dx = theta * (mu - x) * dt + sigma * dW
    Útil para modelar velocidade do vento ou temperatura (que tendem a voltar à média).
    """
    
    def __init__(self, theta, mu, sigma, t_max, dt, x0):
        self.theta = theta # Taxa de reversão média
        self.mu = mu       # Nível médio de longo prazo
        self.sigma = sigma # Volatilidade
        self.t_max = t_max
        self.dt = dt
        self.x0 = x0
        
    def simular_euler(self, num_caminhos=1):
        n = int(self.t_max / self.dt)
        x = np.zeros((n + 1, num_caminhos))
        x[0] = self.x0
        t = np.linspace(0, self.t_max, n + 1)
        
        for i in range(n):
            dx = self.theta * (self.mu - x[i]) * self.dt + self.sigma * np.sqrt(self.dt) * np.random.normal(size=num_caminhos)
            x[i+1] = x[i] + dx
            
        return t, x
