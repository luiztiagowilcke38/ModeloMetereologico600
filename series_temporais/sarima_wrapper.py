
from statsmodels.tsa.statespace.sarimax import SARIMAX
from core.excecoes import ErroConvergenciaModelo

class ModeloSARIMA:
    """
    Wrapper para SARIMA (Seasonal ARIMA).
    Suporta regressores exógenos (X).
    """
    
    def __init__(self, ordem=(1, 1, 1), ordem_sazonal=(1, 1, 1, 12)):
        self.ordem = ordem
        self.ordem_sazonal = ordem_sazonal
        self.modelo = None
        self.resultado = None
        
    def treinar(self, endogena, exogena=None):
        try:
            self.modelo = SARIMAX(endogena, exog=exogena, order=self.ordem, seasonal_order=self.ordem_sazonal)
            self.resultado = self.modelo.fit(disp=False)
        except Exception as e:
            raise ErroConvergenciaModelo(f"Erro no SARIMA: {str(e)}")
            
    def prever(self, passos, exogena_futura=None):
        if self.resultado is None:
            raise Exception("Modelo não treinado.")
        return self.resultado.get_forecast(steps=passos, exog=exogena_futura).predicted_mean
