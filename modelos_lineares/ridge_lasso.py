
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
import numpy as np

class RegressaoRegularizada:
    """
    Modelos lineares com regularização L1 (Lasso) e L2 (Ridge).
    """
    
    def __init__(self, tipo='ridge', alpha=1.0):
        self.tipo = tipo
        if tipo == 'ridge':
            self.modelo = Ridge(alpha=alpha)
        else:
            self.modelo = Lasso(alpha=alpha)
            
    def treinar(self, X, y):
        self.modelo.fit(X, y)
        
    def prever(self, X):
        return self.modelo.predict(X)
        
    def otimizar_hiperparametros(self, X, y):
        """Otimiza alpha usando TimeSeriesSplit."""
        tscv = TimeSeriesSplit(n_splits=5)
        params = {'alpha': [0.1, 1.0, 10.0, 100.0]}
        grid = GridSearchCV(self.modelo, params, cv=tscv, scoring='neg_mean_squared_error')
        grid.fit(X, y)
        self.modelo = grid.best_estimator_
        return grid.best_params_
