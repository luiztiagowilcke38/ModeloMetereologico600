
import numpy as np

class MovimentoBrowniano:
    """Implementa um Processo de Wiener padrão (Movimento Browniano)."""
    
    def __init__(self, t_max, dt):
        """
        Inicializa a simulação.
        
        Args:
            t_max (float): Tempo total de simulação.
            dt (float): Passo de tempo.
        """
        self.t_max = t_max
        self.dt = dt
        self.n = int(t_max / dt)
        
    def simular(self, num_caminhos=1):
        """
        Gera caminhos de movimento browniano.
        dW ~ N(0, dt)
        W(t+dt) = W(t) + dW
        """
        dw = np.sqrt(self.dt) * np.random.normal(size=(self.n, num_caminhos))
        w = np.zeros((self.n + 1, num_caminhos))
        w[1:] = np.cumsum(dw, axis=0)
        t = np.linspace(0, self.t_max, self.n + 1)
        return t, w
