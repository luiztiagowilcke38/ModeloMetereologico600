
import numpy as np

class FiltroKalman:
    """
    Implementação de um Filtro de Kalman escalar simples para suavização e previsão online.
    X(k) = A*X(k-1) + B*u(k) + w
    Z(k) = H*X(k) + v
    """
    
    def __init__(self, A=1, H=1, Q=1e-5, R=0.1, P=1, x0=0):
        self.A = A # Matriz de transição de estado
        self.H = H # Matriz de observação
        self.Q = Q # Covariância do ruído do processo
        self.R = R # Covariância do ruído da medição
        self.P = P # Covariância do erro de estimativa
        self.x = x0 # Estimativa inicial do estado
        
    def atualizar(self, medicao):
        """Passo de predição e correção com nova medição."""
        # Predição
        x_pred = self.A * self.x
        P_pred = self.A * self.P * self.A + self.Q
        
        # Correção (Update)
        K = P_pred * self.H / (self.H * P_pred * self.H + self.R) # Ganho de Kalman
        self.x = x_pred + K * (medicao - self.H * x_pred)
        self.P = (1 - K * self.H) * P_pred
        
        return self.x
    
    def suavizar_serie(self, serie):
        estimativas = []
        for z in serie:
            estimativas.append(self.atualizar(z))
        return np.array(estimativas)
