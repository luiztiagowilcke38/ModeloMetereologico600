
import numpy as np
import pandas as pd
import sys
import os
from datetime import datetime, timedelta

# Adicionar diretório pai ao path para importar core
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.configuracao import config
from core.constantes import LATITUDE_MIN, LATITUDE_MAX, LONGITUDE_MIN, LONGITUDE_MAX

class GeradorDadosClimaticos:
    def __init__(self):
        np.random.seed(config.SEMENTE)
        self.data_inicio = datetime(config.ANO_INICIAL, 1, 1)
        self.data_fim = datetime(config.ANO_FINAL, 12, 31)
        self.dias = (self.data_fim - self.data_inicio).days + 1
        self.datas = [self.data_inicio + timedelta(days=i) for i in range(self.dias)]
        
    def gerar_temperatura(self, t):
        """Simular temperatura com sazonalidade e tendência de aquecimento."""
        # Sazonalidade (pico no Verão/Jan)
        sazonal = 5 * np.cos(2 * np.pi * t / 365.25) 
        # Tendência de aquecimento (0.03 graus por ano aprox)
        tendencia = 0.03 * (t / 365.25)
        # Flutuação aleatória (tipo Ornstein-Uhlenbeck)
        ruido = np.random.normal(0, 2, size=len(t))
        
        temp_base = 20 # Temperatura média anual no Paraná
        return temp_base + sazonal + tendencia + ruido

    def gerar_precipitacao(self, t):
        """Simular precipitação com distribuição gama e sazonalidade."""
        # Sazonalidade (mais úmido no Verão)
        prob_sazonal = 0.4 + 0.2 * np.cos(2 * np.pi * t / 365.25)
        
        precip = np.zeros(len(t))
        for i in range(len(t)):
            if np.random.random() < prob_sazonal[i]:
                # Distribuição Gama para quantidade de chuva
                precip[i] = np.random.gamma(shape=2, scale=5)
                
        return precip

    def gerar_velocidade_vento(self, t):
        """Simular velocidade do vento usando distribuição de Weibull."""
        # Distribuição de Weibull
        vento = np.random.weibull(a=2, size=len(t)) * 5 # fator de escala
        
        # Adicionar alguns eventos extremos
        indices_extremos = np.random.choice(len(t), size=int(len(t)*0.01), replace=False)
        vento[indices_extremos] *= 3
        
        return vento

    def gerar_dataset(self):
        print("Gerando dados climáticos sintéticos...")
        t = np.arange(self.dias)
        
        df = pd.DataFrame({
            'data': self.datas,
            'temperatura': self.gerar_temperatura(t),
            'precipitacao': self.gerar_precipitacao(t),
            'velocidade_vento': self.gerar_velocidade_vento(t),
            'umidade': np.clip(np.random.normal(75, 10, size=len(t)), 30, 100),
            'pressao': np.random.normal(1013, 5, size=len(t))
        })
        
        # Adicionar localizações aleatórias dentro do Paraná
        df['latitude'] = np.random.uniform(LATITUDE_MIN, LATITUDE_MAX, size=len(t))
        df['longitude'] = np.random.uniform(LONGITUDE_MIN, LONGITUDE_MAX, size=len(t))
        
        arquivo_saida = os.path.join(config.DIRETORIO_DADOS, 'dados_climaticos_1990_2025.csv')
        df.to_csv(arquivo_saida, index=False)
        print(f"Dados salvos em {arquivo_saida}")
        return df

if __name__ == "__main__":
    gerador = GeradorDadosClimaticos()
    gerador.gerar_dataset()
