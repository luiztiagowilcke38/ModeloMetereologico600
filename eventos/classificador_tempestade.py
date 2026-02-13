
class ClassificadorTempestade:
    """
    Classifica tempestades e risco de tornados baseado em vento e vorticidade (simulada).
    """
    
    @staticmethod
    def classificar_vento(velocidade_vento_kmh):
        """Escala Beaufort simplificada/adaptada."""
        if velocidade_vento_kmh < 50:
            return "Normal"
        elif velocidade_vento_kmh < 80:
            return "Vendaval"
        elif velocidade_vento_kmh < 118:
            return "Tempestade Severa"
        else:
            return "Furacão/Tornado"
            
    @staticmethod
    def estimar_categoria_tornado(velocidade_vento_kmh):
        """Escala Fujita Melhorada (EF) aproximada."""
        v = velocidade_vento_kmh
        if v < 105:
            return "Sem Tornado"
        elif v < 137:
            return "EF0 (Leve)"
        elif v < 177:
            return "EF1 (Moderado)"
        elif v < 217:
            return "EF2 (Significativo)"
        elif v < 266:
            return "EF3 (Severo)"
        elif v < 322:
            return "EF4 (Devastador)"
        else:
            return "EF5 (Incrível)"
            
    @staticmethod
    def indice_severidade(painel_dados):
        """
        Calcula um índice sintético de 0 a 100 combinando vento e chuva.
        """
        vento = painel_dados['velocidade_vento']
        chuva = painel_dados['precipitacao']
        
        # Pesos arbitrários para índice de impacto
        score = (vento / 150.0) * 60 + (chuva / 100.0) * 40
        return min(score, 100.0)
