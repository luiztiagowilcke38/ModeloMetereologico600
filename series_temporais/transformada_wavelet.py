
import numpy as np
try:
    import pywt
    PYWT_DISPONIVEL = True
except ImportError:
    PYWT_DISPONIVEL = False
    print("AVISO: PyWavelets não encontrado. Usando implementação dummy.")

class TransformadaWavelet:
    """
    Decomposição de séries temporais usando Wavelets para análise multiescala.
    """
    
    def __init__(self, wavelet='db4'):
        self.wavelet = wavelet
        
    def decompor(self, dados, nivel=None):
        if not PYWT_DISPONIVEL:
            return [dados] # Retorna o próprio dado como única "decomposição"
        coeffs = pywt.wavedec(dados, self.wavelet, level=nivel)
        return coeffs
    
    def reconstruir(self, coeffs):
        if not PYWT_DISPONIVEL:
            return coeffs[0]
        return pywt.waverec(coeffs, self.wavelet)
    
    def remover_ruido(self, dados, limiar=0.1):
        if not PYWT_DISPONIVEL:
            # Fallback: média móvel simples
            return np.convolve(dados, np.ones(3)/3, mode='same')
            
        coeffs = self.decompor(dados)
        coeffs_filtrados = []
        for i, c in enumerate(coeffs):
            if i == 0:
                coeffs_filtrados.append(c)
            else:
                coeffs_filtrados.append(pywt.threshold(c, limiar * np.max(np.abs(c)), mode='soft'))
                
        return self.reconstruir(coeffs_filtrados)
