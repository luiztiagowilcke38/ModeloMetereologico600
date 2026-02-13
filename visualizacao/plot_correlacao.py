
import matplotlib.pyplot as plt
import seaborn as sns
import os
from core.configuracao import config

class PlotadorCorrelacao:
    
    @staticmethod
    def plotar_heatmap(matriz_corr, titulo, arquivo_saida):
        plt.figure(figsize=(10, 8))
        sns.heatmap(matriz_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title(titulo)
        plt.tight_layout()
        plt.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close()
        
    @staticmethod
    def plotar_pairplot(df, colunas, arquivo_saida, hue=None):
        pp = sns.pairplot(df[colunas + ([hue] if hue else [])], hue=hue, diag_kind="kde")
        pp.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close()
