
import logging
import sys
import os

def configurar_logger(nome: str, arquivo_log: str = 'sistema.log', nivel=logging.INFO) -> logging.Logger:
    """Função para configurar quantos loggers desejar."""
    formatador = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Criar logger
    logger = logging.getLogger(nome)
    logger.setLevel(nivel)
    
    # Criar handler de console
    handler_console = logging.StreamHandler(sys.stdout)
    handler_console.setFormatter(formatador)
    logger.addHandler(handler_console)
    
    # Criar handler de arquivo
    try:
        handler_arquivo = logging.FileHandler(arquivo_log)
        handler_arquivo.setFormatter(formatador)
        logger.addHandler(handler_arquivo)
    except IOError:
        pass # Fallback para console apenas se não puder criar o arquivo
        
    return logger

def garantir_diretorio(caminho: str):
    if not os.path.exists(caminho):
        os.makedirs(caminho)

class BarraProgresso:
    def __init__(self, total, prefixo='', sufixo='', decimais=1, comprimento=50, preenchimento='█', imprimir_fim="\r"):
        self.total = total
        self.prefixo = prefixo
        self.sufixo = sufixo
        self.decimais = decimais
        self.comprimento = comprimento
        self.preenchimento = preenchimento
        self.imprimir_fim = imprimir_fim
        self.iteracao = 0

    def imprimir(self, iteracao):
        self.iteracao = iteracao
        percentual = ("{0:." + str(self.decimais) + "f}").format(100 * (self.iteracao / float(self.total)))
        comprimento_preenchido = int(self.comprimento * self.iteracao // self.total)
        barra = self.preenchimento * comprimento_preenchido + '-' * (self.comprimento - comprimento_preenchido)
        print(f'\r{self.prefixo} |{barra}| {percentual}% {self.sufixo}', end=self.imprimir_fim)
        # Imprimir Nova Linha ao Completar
        if self.iteracao == self.total: 
            print()
