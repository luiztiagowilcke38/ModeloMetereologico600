
import pandas as pd
import os
import sys

# Adicionar diretório pai ao path para importar core
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.configuracao import config
from core.excecoes import ErroIngestaoDados

def carregar_dados_climaticos(caminho_arquivo=None):
    """Carregar dados climáticos do CSV."""
    if caminho_arquivo is None:
        caminho_arquivo = os.path.join(config.DIRETORIO_DADOS, 'dados_climaticos_1990_2025.csv')
    
    if not os.path.exists(caminho_arquivo):
        from dados.gerador import GeradorDadosClimaticos
        print("Arquivo de dados não encontrado. Gerando novo dataset...")
        gerador = GeradorDadosClimaticos()
        gerador.gerar_dataset()
        
    try:
        df = pd.read_csv(caminho_arquivo, parse_dates=['data'])
        return df
    except Exception as e:
        raise ErroIngestaoDados(f"Falha ao carregar dados de {caminho_arquivo}: {str(e)}")
