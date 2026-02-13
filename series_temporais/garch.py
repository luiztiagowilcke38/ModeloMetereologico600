
import numpy as np
import pandas as pd
try:
    from arch import arch_model
    ARCH_DISPONIVEL = True
except ImportError:
    ARCH_DISPONIVEL = False
    print("AVISO: Biblioteca 'arch' não encontrada. GARCH será simulado.")

class ModeloGARCH:
    """
    Implementação de GARCH (Generalized Autoregressive Conditional Heteroskedasticity)
    para modelagem de volatilidade.
    """
    
    def __init__(self, p=1, q=1):
        self.p = p
        self.q = q
        self.modelo = None
        self.resultado = None
        
    def treinar(self, retornos):
        """
        Treina o modelo nos retornos (ou resíduos) da série.
        """
        if ARCH_DISPONIVEL:
            self.modelo = arch_model(retornos * 100, vol='Garch', p=self.p, q=self.q)
            self.resultado = self.modelo.fit(disp='off')
        else:
            # Mock treino
            self.vol_historica = np.std(retornos)
        
    def prever_volatilidade(self, horizonte=1):
        if ARCH_DISPONIVEL:
            if self.resultado is None:
                raise Exception("GARCH não treinado.")
            previsao = self.resultado.forecast(horizon=horizonte)
            return np.sqrt(previsao.variance.values[-1, :]) / 100.0
        else:
            # Fallback: retorna volatilidade constante
            return np.full(horizonte, self.vol_historica)
