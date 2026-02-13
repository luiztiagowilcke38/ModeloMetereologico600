
import pandas as pd
import numpy as np

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATSMODELS_DISPONIVEL = True
except ImportError:
    STATSMODELS_DISPONIVEL = False

class SuavizacaoExponencial:
    """
    Método Holt-Winters para tendência e sazonalidade.
    """
    
    def __init__(self, sazonalidade='add', periodos_sazonais=365):
        self.sazonalidade = sazonalidade
        self.periodos = periodos_sazonais
        self.modelo = None
        self.resultado = None
        self.dados_treino = None
        
    def treinar(self, dados):
        self.dados_treino = dados
        if STATSMODELS_DISPONIVEL:
            try:
                self.modelo = ExponentialSmoothing(dados, seasonal=self.sazonalidade, seasonal_periods=self.periodos,
                                                   trend='add', initialization_method="estimated")
                self.resultado = self.modelo.fit()
            except:
                self.resultado = None
        
    def prever(self, passos):
        if STATSMODELS_DISPONIVEL and self.resultado:
            return self.resultado.forecast(passos)
        else:
            # Fallback: Repetir sazonalidade (se possível) ou média móvel
            # Simples repetição do último ciclo sazonal
            ciclo = self.dados_treino.iloc[-self.periodos:].values
            previsoes = []
            for i in range(passos):
                previsoes.append(ciclo[i % len(ciclo)])
            return pd.Series(previsoes)
