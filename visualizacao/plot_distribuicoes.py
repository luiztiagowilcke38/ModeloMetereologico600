
import matplotlib.pyplot as plt
import seaborn as sns
import os
from core.configuracao import config
import scipy.stats as stats

class PlotadorDistribuicoes:
    
    @staticmethod
    def plotar_histograma_kde(dados, titulo, arquivo_saida):
        plt.figure(figsize=(10, 6))
        sns.histplot(dados, kde=True, stat="density", linewidth=0)
        plt.title(titulo)
        plt.tight_layout()
        plt.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close()
        
    @staticmethod
    def plotar_qq_plot(dados, titulo, arquivo_saida):
        plt.figure(figsize=(8, 8))
        stats.probplot(dados, dist="norm", plot=plt)
        plt.title(titulo)
        plt.tight_layout()
        plt.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close()
