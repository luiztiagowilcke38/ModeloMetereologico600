
import pandas as pd
import numpy as np
from core.excecoes import ErroConvergenciaModelo

try:
    from statsmodels.tsa.arima.model import ARIMA
    STATSMODELS_DISPONIVEL = True
except ImportError:
    STATSMODELS_DISPONIVEL = False
    print("AVISO: statsmodels não encontrado. Usando média móvel simples como fallback.")

class ModeloARIMA:
    """
    Wrapper para o modelo ARIMA (AutoRegressive Integrated Moving Average).
    """
    
    def __init__(self, ordem=(1, 1, 1)):
        self.ordem = ordem
        self.modelo = None
        self.resultado = None
        self.dados_treino = None
        
    def treinar(self, series_temporal):
        self.dados_treino = series_temporal
        if STATSMODELS_DISPONIVEL:
            try:
                self.modelo = ARIMA(series_temporal, order=self.ordem)
                self.resultado = self.modelo.fit()
            except Exception as e:
                print(f"Erro no ARIMA real: {e}. Usando fallback.")
                self.resultado = None
        
    def prever(self, passos):
        if STATSMODELS_DISPONIVEL and self.resultado:
            return self.resultado.forecast(steps=passos)
        else:
            # Fallback: Média dos últimos N pontos (Naïve) + tendência linear simples
            y = self.dados_treino.values
            ultimo_valor = y[-1]
            tendencia = (y[-1] - y[0]) / len(y) # Tendência linear muito simples
            previsoes = [ultimo_valor + tendencia * (i+1) for i in range(passos)]
            # Retorna como Series com índice fake (ou array se preferir)
            return pd.Series(previsoes)
    
    def resumo(self):
        if STATSMODELS_DISPONIVEL and self.resultado:
            return self.resultado.summary()
        return "Modelo rodando em modo de compatibilidade (sem statsmodels)."
