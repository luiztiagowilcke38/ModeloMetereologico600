
from sklearn.linear_model import BayesianRidge

class RegressaoBayesiana:
    """
    Regressão Bayesiana: Trata os coeficientes da regressão como variáveis aleatórias.
    Fornece incerteza nas estimativas.
    """
    
    def __init__(self):
        self.modelo = BayesianRidge()
        
    def treinar(self, X, y):
        self.modelo.fit(X, y)
        
    def prever(self, X, retornar_desvio=True):
        """
        Retorna a média e o desvio padrão da previsão.
        """
        return self.modelo.predict(X, return_std=retornar_desvio)
