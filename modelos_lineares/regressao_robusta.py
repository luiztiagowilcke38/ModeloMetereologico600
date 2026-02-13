
from sklearn.linear_model import RANSACRegressor, HuberRegressor

class RegressaoRobusta:
    """
    Modelos robustos a outliers nos dados.
    Essencial para dados climáticos que podem conter erros de medição ou eventos extremos anômalos.
    """
    
    def __init__(self, tipo='huber'):
        if tipo == 'huber':
            self.modelo = HuberRegressor()
        else:
            self.modelo = RANSACRegressor()
            
    def treinar(self, X, y):
        self.modelo.fit(X, y)
        
    def prever(self, X):
        return self.modelo.predict(X)
