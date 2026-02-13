
import os
from dataclasses import dataclass

@dataclass
class ConfiguracaoSimulacao:
    ANO_INICIAL: int = 1990
    ANO_FINAL: int = 2025
    HORIZONTE_PREVISAO_ANOS: int = 2 # 2026-2027
    SEMENTE: int = 42
    NUM_SIMULACOES: int = 1000
    PASSO_TEMPO: float = 1.0 / 365.0 # Passo diário
    
    # Caminhos
    DIRETORIO_BASE: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DIRETORIO_DADOS: str = os.path.join(DIRETORIO_BASE, 'arquivos_dados')
    DIRETORIO_SAIDA: str = os.path.join(DIRETORIO_BASE, 'saida')
    
    def __post_init__(self):
        os.makedirs(self.DIRETORIO_DADOS, exist_ok=True)
        os.makedirs(self.DIRETORIO_SAIDA, exist_ok=True)

config = ConfiguracaoSimulacao()
