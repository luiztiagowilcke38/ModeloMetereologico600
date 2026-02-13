
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

class ModeloElasticNet:
    """
    Combina regularização L1 e L2.
    Útil quando há muitas variáveis correlacionadas.
    """
    
    def __init__(self, alpha=1.0, l1_ratio=0.5):
        self.modelo = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
        
    def treinar(self, X, y):
        self.modelo.fit(X, y)
        
    def prever(self, X):
        return self.modelo.predict(X)
