
import pandas as pd
import numpy as np
# Se o prophet não estiver instalado, criamos um mock funcional básico para não quebrar a execução
try:
    from prophet import Prophet
    PROPHET_DISPONIVEL = True
except ImportError:
    PROPHET_DISPONIVEL = False

class AdaptadorProphet:
    """
    Adaptador para o Facebook Prophet.
    """
    
    def __init__(self):
        self.modelo = None
        
    def treinar(self, df):
        """
        Espera dataframe com colunas 'ds' (data) e 'y' (valor).
        """
        if PROPHET_DISPONIVEL:
            self.modelo = Prophet()
            self.modelo.fit(df)
        else:
            print("AVISO: Biblioteca Prophet não encontrada. Usando modo simulação linear básico.")
            self.x_treino = np.arange(len(df))
            self.y_treino = df['y'].values
            self.coef = np.polyfit(self.x_treino, self.y_treino, 1) # Linha de tendência simples
            
    def prever(self, periodos):
        if PROPHET_DISPONIVEL:
            futuro = self.modelo.make_future_dataframe(periods=periodos)
            previsao = self.modelo.predict(futuro)
            return previsao[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
        else:
            # Fallback simples
            ultimo_idx = self.x_treino[-1]
            novos_x = np.arange(ultimo_idx + 1, ultimo_idx + 1 + periodos)
            y_pred = np.polyval(self.coef, novos_x)
            
            # Criar dataframe fake
            datas = pd.date_range(start='2025-01-01', periods=periodos) # Exemplo
            return pd.DataFrame({
                'ds': datas,
                'yhat': y_pred,
                'yhat_lower': y_pred * 0.95,
                'yhat_upper': y_pred * 1.05
            })
