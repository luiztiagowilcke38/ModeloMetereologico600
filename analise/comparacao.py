
import pandas as pd

class Comparador:
    
    def __init__(self, metricas_classe):
        self.metricas = metricas_classe
        
    def comparar(self, df_real, df_previsto, coluna_alvo):
        """
        Gera um relatório comparativo.
        Supõe que os índices/datas estão alinhados.
        """
        y_real = df_real[coluna_alvo].values
        y_pred = df_previsto[coluna_alvo].values # Ou coluna com nome diferente, ajustar depois
        
        relatorio = {
            'RMSE': self.metricas.calcular_rmse(y_real, y_pred),
            'MAE': self.metricas.calcular_mae(y_real, y_pred),
            'MAPE': self.metricas.calcular_mape(y_real, y_pred)
        }
        return relatorio
