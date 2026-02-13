
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from core.configuracao import config

# Configuração de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("paper")

class PlotadorSeries:
    
    @staticmethod
    def plotar_evolucao_temporal(df, coluna_x, coluna_y, titulo, arquivo_saida):
        plt.figure(figsize=(12, 6))
        sns.lineplot(data=df, x=coluna_x, y=coluna_y, linewidth=1.5)
        plt.title(titulo)
        plt.xlabel(coluna_x.capitalize())
        plt.ylabel(coluna_y.capitalize())
        plt.tight_layout()
        plt.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close()
        
    @staticmethod
    def plotar_decomposicao_sazonal(resultado_decomposicao, arquivo_saida):
        # Assume resultado do statsmodels seasonal_decompose
        fig = resultado_decomposicao.plot()
        fig.set_size_inches(12, 8)
        fig.tight_layout()
        fig.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close(fig)
