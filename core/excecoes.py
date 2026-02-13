
class ErroPrevisaoTempestade(Exception):
    """Classe base para exceções neste módulo."""
    pass

class ErroIngestaoDados(ErroPrevisaoTempestade):
    """Exceção levantada para erros no processo de ingestão de dados."""
    pass

class ErroConvergenciaModelo(ErroPrevisaoTempestade):
    """Exceção levantada quando um modelo matemático falha em convergir."""
    pass

class ErroParametroInvalido(ErroPrevisaoTempestade):
    """Exceção levantada para configurações ou parâmetros de modelo inválidos."""
    pass
