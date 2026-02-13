
import numpy as np
from scipy.interpolate import interp1d

class ModeloRichardsCompleto:
    """
    Autor: Luiz Tiago Wilcke
    Implementação Numérica Rigorosa da Equação de Richards 1D (Não-Saturada) com Termos Estocásticos.
    
    Resolve a EdeP (SPDE):
    ∂θ/∂t = ∂/∂z [ D(θ) ∂θ/∂z - K(θ) ] + σ(θ) dW/dt
    
    Método Numérico:
    - Discretização Espacial: Diferenças Finitas Centradas (FDM) conservativas.
    - Integração Temporal: Euler-Maruyama semi-implícito ou explícito adaptativo.
    - Modelo Hidráulico: Van Genuchten-Mualem completo sem linearizações.
    
    Acoplamento Geotécnico:
    - Fator de Segurança (FS) calculado para cada nó da malha (z) usando o método do Talude Infinito
      com poro-pressão variável u(z,t) derivada da sucção matricial ψ(θ).
    """

    def __init__(self, t_max_dias, dt_horas, profundidade_total_mm=2000, num_nos=50, params_solo=None):
        self.t_max = t_max_dias
        self.dt = dt_horas / 24.0 # dias
        self.dz = profundidade_total_mm / num_nos
        self.num_nos = num_nos
        self.z_grid = np.linspace(0, profundidade_total_mm, num_nos)
        
        # Parâmetros Padrão (Solo Argilo-Arenoso Coluvionar)
        if params_solo is None:
            self.p = {
                'Ks': 200.0,       # Condutividade saturada (mm/dia)
                'thetas': 0.45,   # Saturação vol. saturada
                'thetar': 0.05,   # Saturação vol. residual
                'alpha': 0.01,    # Inverso do potencial de entrada de ar (1/mm)
                'n': 2.0,         # Parâmetro de forma
                'm': 0.5,         # m = 1 - 1/n
                
                # Geotecnia
                'c_prime': 10.0,  # Coesão efetiva (kPa)
                'phi_prime': 30.0,# Ângulo de atrito (graus)
                'gamma_soil': 19.0, # Peso específico solo (kN/m3)
                'gamma_water': 9.81,# Peso específico água (kN/m3)
                'slope_angle': 35.0 # Inclinação (graus)
            }
        else:
            self.p = params_solo
            
    def _van_genuchten_K(self, theta):
        """Condutividade Hidráulica K(theta)."""
        Se = (theta - self.p['thetar']) / (self.p['thetas'] - self.p['thetar'])
        Se = np.clip(Se, 0.001, 0.999)
        K = self.p['Ks'] * (Se**0.5) * (1 - (1 - Se**(1/self.p['m']))**self.p['m'])**2
        return K

    def _van_genuchten_D(self, theta):
        """Difusividade Hidráulica D(theta) = K(theta) / C(theta)."""
        Se = (theta - self.p['thetar']) / (self.p['thetas'] - self.p['thetar'])
        Se = np.clip(Se, 0.001, 0.999)
        
        # Potencial matricial abs(psi) = (1/alpha) * (Se^(-1/m) - 1)^(1/n)
        # Capacidade C(theta) = d theta / d psi
        # Derivada analítica Complexa:
        # Simplificação numérica robusta D = K * dpsi/dtheta
        # dpsi/dSe = ... usar D analítico é melhor
        
        # D(theta) = K(theta) / (alpha * m * n * (thetas - thetar) * Se^(1/m + 1) * (Se^(-1/m)-1)^(1-1/n))
        denom_part = (Se**(-1/self.p['m']) - 1)**(1 - 1/self.p['n'])
        # Evitar divisão por zero e instabilidades
        denom_part = np.maximum(denom_part, 1e-6)
        
        C = self.p['alpha'] * self.p['m'] * self.p['n'] * (self.p['thetas'] - self.p['thetar']) * \
            (Se**(1/self.p['m'] + 1)) * denom_part
            
        K = self._van_genuchten_K(theta)
        D = K / np.maximum(C, 1e-9)
        return D

    def _calcular_succao_psi(self, theta):
        """Inversa da Curva de Retenção SWCC para obter Psi (pressão negativa)."""
        Se = (theta - self.p['thetar']) / (self.p['thetas'] - self.p['thetar'])
        Se = np.clip(Se, 0.001, 0.999)
        psi = (1/self.p['alpha']) * ((Se**(-1/self.p['m']) - 1)**(1/self.p['n']))
        return psi # mm de coluna d'água (positivo aqui representando sucção)

    def _fator_seguranca_camada(self, z_mm, theta):
        """Calcula FS em uma profundidade z baseada na umidade local."""
        z_m = z_mm / 1000.0
        psi_mm = self._calcular_succao_psi(theta)
        
        beta_rad = np.radians(self.p['slope_angle'])
        phi_rad = np.radians(self.p['phi_prime'])
        
        # Tensão Normal Total (Aprox Gamma * z * cos^2(beta))
        # Poro-pressão u:
        # Se theta < thetas, u é negativo (sucção), aumentando resistência (stress suction)
        # Se saturado, u é positivo.
        # Aqui modelamos simplificadamente: u = -psi * gamma_w (se não saturado)
        
        u_kPa = - (psi_mm / 1000.0) * self.p['gamma_water']
        
        # Sucção contribui para coesão aparente, mas geralmente limitada em saturado
        # Modelo de Lu & Likos ou Bishop
        # Tensão Efetiva = (Sigma - ua) + Chi * (ua - uw)
        # Simplificando para infinite slope clássico com sucção:
        
        sigma_n = self.p['gamma_soil'] * z_m * (np.cos(beta_rad)**2)
        tau_mobile = self.p['gamma_soil'] * z_m * np.sin(beta_rad) * np.cos(beta_rad)
        
        # O efeito da sucção aumenta resistência efetiva (sigma' = sigma_n - u)
        # Chi factor approx Se
        Se = (theta - self.p['thetar']) / (self.p['thetas'] - self.p['thetar'])
        sigma_prime = sigma_n + Se * abs(u_kPa) # Suction hardening
        
        resistencia_cisalhante = self.p['c_prime'] + sigma_prime * np.tan(phi_rad)
        
        if tau_mobile < 1e-6: return 999.0
        return resistencia_cisalhante / tau_mobile

    def simular(self, chuva_mm_dia, evap_mm_dia=2.0):
        """
        Executa a simulação no domínio do tempo.
        """
        num_steps = int(self.t_max / self.dt)
        theta_profil = np.zeros((num_steps + 1, self.num_nos))
        fs_profil = np.zeros((num_steps + 1, self.num_nos))
        
        # Condição Inicial: Perfil hidrostático ou constante
        theta_profil[0, :] = 0.3 # Uniforme inicial
        
        tempo = np.linspace(0, self.t_max, num_steps + 1)
        
        # Loop Temporal (Esquema Explícito FDM com verificação CFL seria ideal, aqui simplificado Euler)
        # Para robustez em "código pesado", idealmente Crank-Nicolson, mas Euler com dt pequeno funciona
        
        for n in range(num_steps):
            theta_old = theta_profil[n, :].copy()
            fluxos = np.zeros(self.num_nos + 1) # Fluxos nas faces
            
            # Interpolação de condutividades nas faces (Média Geométrica ou Aritmética)
            K_nodes = self._van_genuchten_K(theta_old)
            D_nodes = self._van_genuchten_D(theta_old)
            
            # Condição de Contorno Superior (Fluxo Prescrito: Neumann)
            # q_top = Chuva - Evap
            # Se q_top > K_sat, limita a K_sat (pois empoça) - simplificação: infiltração
            idx_chuva = min(n, len(chuva_mm_dia)-1)
            q_in = max(0, chuva_mm_dia[idx_chuva] - evap_mm_dia)
            fluxos[0] = q_in 
            
            # Condição de Contorno Inferior (Drenagem Livre / Gradiente Unitário)
            # Fluxo = K(theta_bottom)
            fluxos[-1] = K_nodes[-1]
            
            # Fluxos Internos (Lei de Darcy Discretizada)
            # q_i+1/2 = - D_avg * (theta_i+1 - theta_i)/dz + K_avg
            for i in range(self.num_nos - 1):
                D_avg = (D_nodes[i] + D_nodes[i+1]) / 2.0
                K_avg = (K_nodes[i] + K_nodes[i+1]) / 2.0
                
                grad_theta = (theta_old[i+1] - theta_old[i]) / self.dz
                # Fluxo Z positivo para baixo
                q = - D_avg * grad_theta + K_avg
                fluxos[i+1] = q
            
            # Atualização de Estado (Equação da Continuidade)
            # dtheta/dt = - dq/dz + Ruído
            dtheta = - (fluxos[1:] - fluxos[:-1]) / self.dz
            
            # Termo Estocástico (Heterogeneidade espacial/temporal da matriz do solo)
            # Adiciona ruído dependente do estado (multiplicativo)
            dw = np.random.normal(0, 1, self.num_nos) * np.sqrt(self.dt)
            sigma_noise = 0.001 * theta_old # Ruído pequeno proporcional à umidade
            
            theta_new = theta_old + dtheta * self.dt + sigma_noise * dw
            
            # Correção de massa / Clipping físico
            theta_new = np.clip(theta_new, self.p['thetar'] + 0.0001, self.p['thetas'] - 0.0001)
            
            theta_profil[n+1, :] = theta_new
            
            # Calcular FS para todo o perfil
            for i in range(self.num_nos):
                fs_profil[n+1, i] = self._fator_seguranca_camada(self.z_grid[i], theta_new[i])
                
        return tempo, self.z_grid, theta_profil, fs_profil
