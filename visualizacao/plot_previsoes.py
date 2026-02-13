
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from core.configuracao import config

class PlotadorPrevisoes:
    
    @staticmethod
    def plotar_previsao_fan(datas_hist, y_hist, datas_fut, y_mu, y_std, titulo, arquivo_saida):
        """
        Plota histórico + previsão com intervalo de confiança (Fan Chart).
        """
        plt.figure(figsize=(14, 7))
        
        # Histórico
        plt.plot(datas_hist, y_hist, label='Histórico', color='black', alpha=0.7)
        
        # Previsão média
        plt.plot(datas_fut, y_mu, label='Previsão Média', color='blue')
        
        # Intervalos de Confiança (Simulando Fan Chart)
        for i, alpha in enumerate([0.1, 0.2, 0.3]):
            fator = 1.0 + i * 0.5 
            plt.fill_between(datas_fut, 
                             y_mu - fator * y_std, 
                             y_mu + fator * y_std, 
                             color='blue', alpha=alpha, label=f'IC {int((1-alpha)*100)}%' if i==0 else "")
            
        plt.title(titulo)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close()
        
    @staticmethod
    def plotar_caminhos_monte_carlo(t, caminhos, titulo, arquivo_saida):
        """
        Plota múltiplos caminhos de simulação estocástica (SDEs).
        """
        plt.figure(figsize=(12, 6))
        # Plotar primeiros 50 caminhos para não poluir
        num = min(caminhos.shape[1], 50)
        plt.plot(t, caminhos[:, :num], alpha=0.2, linewidth=0.5)
        plt.plot(t, np.mean(caminhos, axis=1), color='red', linewidth=2, label='Média')
        plt.title(titulo)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(config.DIRETORIO_SAIDA, arquivo_saida))
        plt.close()
