
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

class AnalisadorCorrelacao:
    
    @staticmethod
    def calcular_matriz_correlacao(df):
        return df.corr()
        
    @staticmethod
    def teste_granger(df, maxleags=5):
        """Wrapper simples para teste de causalidade de Granger."""
        from statsmodels.tsa.stattools import grangercausalitytests
        # Retorna apenas log básico por enquanto
        try:
            # Testando se Vento causa Chuva? (Exemplo)
            return grangercausalitytests(df[['precipitacao', 'velocidade_vento']], maxlag=maxleags, verbose=False)
        except:
            return "Dados insuficientes ou singulares para Granger."
