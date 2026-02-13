
import numpy as np

class SolucionadorMilstein:
    """Implementa o método de Milstein para maior precisão (ordem 1.0 forte)."""
    
    @staticmethod
    def resolver(drift_func, diffusion_func, diffusion_derivative_func, t_max, dt, x0, num_caminhos=1):
        """
        Resolve dX = a(t, X)dt + b(t, X)dW
        Requer b'(t, X) - derivada da difusão em relação a X.
        
        Args:
            drift_func: função a(t, x)
            diffusion_func: função b(t, x)
            diffusion_derivative_func: função b_prime(t, x)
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
            
            b = diffusion_func(current_t, current_x)
            b_prime = diffusion_derivative_func(current_t, current_x)
            
            dx = drift_func(current_t, current_x) * dt + \
                 b * dw + \
                 0.5 * b * b_prime * (dw**2 - dt)
            
            x[i+1] = current_x + dx
            
        return t, x
