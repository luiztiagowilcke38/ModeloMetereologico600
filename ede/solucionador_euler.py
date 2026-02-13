
import numpy as np

class SolucionadorEuler:
    """Implementa o método de Euler-Maruyama para EDEs genéricas."""
    
    @staticmethod
    def resolver(drift_func, diffusion_func, t_max, dt, x0, num_caminhos=1):
        """
        Resolve dX = a(t, X)dt + b(t, X)dW
        
        Args:
            drift_func: função a(t, x)
            diffusion_func: função b(t, x)
            t_max: tempo total
            dt: passo de tempo
            x0: condição inicial
            num_caminhos: número de trajetórias
        """
        n = int(t_max / dt)
        t = np.linspace(0, t_max, n + 1)
        x = np.zeros((n + 1, num_caminhos))
        x[0] = x0
        
        sqrt_dt = np.sqrt(dt)
        
        for i in range(n):
            current_t = t[i]
            current_x = x[i]
            
            dw = np.random.normal(0, 1, num_caminhos) * sqrt_dt
            
            dx = drift_func(current_t, current_x) * dt + \
                 diffusion_func(current_t, current_x) * dw
            
            x[i+1] = current_x + dx
            
        return t, x
