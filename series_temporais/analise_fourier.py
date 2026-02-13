
import numpy as np

class AnaliseFourier:
    """
    Utiliza Transformada Rápida de Fourier (FFT) para identificar
    ciclos e frequências dominantes nos dados climáticos.
    """
    
    @staticmethod
    def identificar_frequencias(dados, passo_tempo=1.0):
        """
        Retorna as frequências dominantes e suas amplitudes.
        """
        n = len(dados)
        fft_vals = np.fft.fft(dados)
        freqs = np.fft.fftfreq(n, d=passo_tempo)
        
        # Apenas frequências positivas
        mask = freqs > 0
        freqs = freqs[mask]
        amplitudes = np.abs(fft_vals)[mask] / n
        
        # Ordenar por amplitude
        indices = np.argsort(amplitudes)[::-1]
        return freqs[indices], amplitudes[indices]
    
    @staticmethod
    def filtrar_sinal(dados, n_componentes=5):
        """
        Reconstroi o sinal usando apenas os N componentes de frequência mais fortes.
        """
        fft_vals = np.fft.fft(dados)
        amplitudes = np.abs(fft_vals)
        
        # Zerar componentes fracos
        indices = np.argsort(amplitudes)
        # Manter os ultimos n_componentes (os maiores, lembrando da simetria)
        # Simplificação: zera tudo abaixo de um limiar relativo
        limiar = np.sort(amplitudes)[-n_componentes*2] # *2 por causa das frequencias negativas
        
        fft_filtrado = fft_vals.copy()
        fft_filtrado[amplitudes < limiar] = 0
        
        return np.fft.ifft(fft_filtrado).real
