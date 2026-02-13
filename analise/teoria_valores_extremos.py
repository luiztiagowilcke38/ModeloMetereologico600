
import numpy as np
from scipy.stats import genextreme

class TeoriaValoresExtremos:
    """
    Ajuste de Distribuição Generalizada de Valores Extremos (GEV) para máximos em bloco.
    """
    
    @staticmethod
    def ajustar_gev(maximos_bloco):
        """
        Ajusta a distribuição GEV aos dados.
        Retorna shape (c), location (loc), scale (scale).
        Nota: Scipy usa sinal oposto para shape parameter (ksi) comparado a literatura tradicional.
        """
        c, loc, scale = genextreme.fit(maximos_bloco)
        return {'forma': c, 'localizacao': loc, 'escala': scale}
        
    @staticmethod
    def calcular_probabilidade_excedencia(parametros, valor):
        c, loc, scale = parametros['forma'], parametros['localizacao'], parametros['escala']
        # Survival function = 1 - CDF
        prob = genextreme.sf(valor, c, loc=loc, scale=scale)
        return prob
