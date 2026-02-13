
import numpy as np
from .browniano import MovimentoBrowniano

class SaltoDifusao:
    """
    Modelo de Salto-Difusão de Merton.
    Adiciona saltos de Poisson a um movimento geométrico browniano.
    Útil para modelar eventos extremos repentinos (tempestades, "cisnes negros").
    """
    
    def __init__(self, mu, sigma, lambda_salto, mu_salto, sigma_salto, t_max, dt, s0):
        self.mu = mu
        self.sigma = sigma
        self.lambda_salto = lambda_salto # Intensidade do salto (eventos por ano)
        self.mu_salto = mu_salto         # Média do tamanho do salto (log)
        self.sigma_salto = sigma_salto   # Desvio padrão do tamanho do salto
        self.t_max = t_max
        self.dt = dt
        self.s0 = s0
        
    def simular(self, num_caminhos=1):
        n = int(self.t_max / self.dt)
        t = np.linspace(0, self.t_max, n + 1)
        
        # Parte difusiva
        s = np.zeros((n + 1, num_caminhos))
        s[0] = self.s0
        
        # Simulação passo a passo
        for i in range(n):
            # Difusão normal
            dw = np.random.normal(0, np.sqrt(self.dt), num_caminhos)
            
            # Saltos (Processo de Poisson)
            # dn = 1 se ocorrer salto, 0 caso contrário
            dn = np.random.poisson(self.lambda_salto * self.dt, num_caminhos)
            
            # Tamanho do salto (Log-normal)
            j = np.exp(np.random.normal(self.mu_salto, self.sigma_salto, num_caminhos)) - 1
            
            # Evolução: dS/S = (mu - lambda*k)dt + sigma*dW + dJ
            # Aproximação Euler discretizada
            ds_diff = self.mu * s[i] * self.dt + self.sigma * s[i] * dw
            ds_jump = s[i] * (np.exp(np.random.normal(self.mu_salto, self.sigma_salto, num_caminhos)) * dn)
             
            # Forma simples: Merton Jump Diffusion na solução exata
            # Mas aqui faremos iterativo para flexibilidade
            
            # Salto multiplicativo
            salto_fator = np.ones(num_caminhos)
            # Se houver salto(s)
            mascara_salto = dn > 0
            if np.any(mascara_salto):
                 # Soma de n variáveis normais se dn > 1, mas simplificando para 1 salto por passo max relevante
                 log_salto = np.random.normal(self.mu_salto, self.sigma_salto, num_caminhos) * dn
                 salto_fator = np.exp(log_salto)

            s[i+1] = s[i] * np.exp((self.mu - 0.5*self.sigma**2)*self.dt + self.sigma*dw) * salto_fator
            
        return t, s
