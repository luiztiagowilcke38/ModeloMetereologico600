
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

class MetricasAvaliacao:
    
    @staticmethod
    def calcular_rmse(y_real, y_pred):
        return np.sqrt(mean_squared_error(y_real, y_pred))
        
    @staticmethod
    def calcular_mae(y_real, y_pred):
        return mean_absolute_error(y_real, y_pred)
        
    @staticmethod
    def calcular_mape(y_real, y_pred):
        y_real, y_pred = np.array(y_real), np.array(y_pred)
        # Evitar divisão por zero
        y_real = np.where(y_real == 0, 1e-6, y_real)
        return np.mean(np.abs((y_real - y_pred) / y_real)) * 100
        
    @staticmethod
    def crps_normal(mu, sigma, y):
        """
        Continuous Ranked Probability Score (CRPS) assumindo distribuição normal N(mu, sigma) para a previsão.
        """
        from scipy.stats import norm
        # Padronização
        z = (y - mu) / sigma
        pdf = norm.pdf(z)
        cdf = norm.cdf(z)
        crps = sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / np.sqrt(np.pi))
        return np.mean(crps)
