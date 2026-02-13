
from statsmodels.tsa.stattools import adfuller, kpss

class TestesEstatisticos:
    
    @staticmethod
    def teste_adf(serie):
        """Augmented Dickey-Fuller para testar raiz unitária (não-estacionariedade)."""
        resultado = adfuller(serie.dropna())
        return {
            'Estatistica-ADF': resultado[0],
            'p-valor': resultado[1],
            'Estacionario': resultado[1] < 0.05
        }
        
    @staticmethod
    def teste_kpss(serie):
        """Kwiatkowski-Phillips-Schmidt-Shin (KPSS). H0: Estacionário."""
        try:
            resultado = kpss(serie.dropna(), regression='c', nlags="auto")
            return {
                'Estatistica-KPSS': resultado[0],
                'p-valor': resultado[1],
                'Estacionario': resultado[1] > 0.05
            }
        except:
            return {'Erro': 'Falha no cálculo do KPSS'}
