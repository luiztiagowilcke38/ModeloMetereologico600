
import numpy as np

class AnaliseRiscoEnchente:
    """
    Avalia o risco de enchentes baseado em precipitação acumulada e nível de rios (simulado).
    """
    
    def __init__(self, limiar_critico_mm=100.0, tempo_retorno_anos=100):
        self.limiar = limiar_critico_mm
        self.tempo_retorno = tempo_retorno_anos
        
    def calcular_risco_imediato(self, precipitacao_acumulada_7dias):
        """
        Retorna probabilidade de enchente (0 a 1) baseada na chuva acumulada recente
        usando uma função sigmoide logística calibrada.
        """
        # Se precip > limiar, risco > 0.5
        # Slope ajustado para transição suave
        k = 0.1 
        x0 = self.limiar
        probabilidade = 1 / (1 + np.exp(-k * (precipitacao_acumulada_7dias - x0)))
        return probabilidade

    def estimar_periodo_retorno(self, serie_maximos_anuais, valor_evento):
        """
        Estima o perído de retorno de um evento usando Gumbel.
        T = 1 / (1 - F(x))
        """
        media = np.mean(serie_maximos_anuais)
        std = np.std(serie_maximos_anuais)
        
        # Parâmetros de Gumbel (método dos momentos)
        beta = std * np.sqrt(6) / np.pi
        mu = media - 0.57721 * beta
        
        # CDF Gumbel: F(x) = exp(-exp(-(x-mu)/beta))
        prob_nao_exceder = np.exp(-np.exp(-(valor_evento - mu) / beta))
        
        # Probabilidade de exceder
        prob_exceder = 1 - prob_nao_exceder
        
        if prob_exceder == 0:
             return float('inf')
             
        periodo_retorno = 1 / prob_exceder
        return periodo_retorno
