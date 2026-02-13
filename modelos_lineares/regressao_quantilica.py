
from sklearn.linear_model import QuantileRegressor
import numpy as np

class RegressaoQuantilica:
    """
    Estima a mediana condicional ou outros quantis.
    Crucial para estimar extremos (quantil 0.95 ou 0.99 de chuva/vento).
    """
    
    def __init__(self, quantil=0.95):
        self.modelo = QuantileRegressor(quantile=quantil, alpha=0, solver='highs')
        
    def treinar(self, X, y):
        self.modelo.fit(X, y)
        
    def prever(self, X):
        return self.modelo.predict(X)
