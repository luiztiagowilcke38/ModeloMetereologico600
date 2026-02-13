
import os
import sys
# Autor: Luiz Tiago Wilcke
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Importações dos módulos locais
from core.configuracao import config
from core.utilitarios import configurar_logger
from dados.carregador import carregar_dados_climaticos
from dados.geo_processador import GeoProcessador

# EDE
from ede.browniano import MovimentoBrowniano
from ede.browniano_geometrico import BrownianoGeometrico
from ede.ornstein_uhlenbeck import OrnsteinUhlenbeck
from ede.cir import ProcessoCIR
from ede.salto_difusao import SaltoDifusao
from ede.volatilidade_estocastica import HestonModel

# Séries Temporais
from series_temporais.arima_wrapper import ModeloARIMA
from series_temporais.analise_fourier import AnaliseFourier
from series_temporais.transformada_wavelet import TransformadaWavelet
from series_temporais.suavizacao_exponencial import SuavizacaoExponencial

# Modelos Lineares
from modelos_lineares.regressao_quantilica import RegressaoQuantilica

# Análise e Eventos
from analise.metricas import MetricasAvaliacao
from analise.teoria_valores_extremos import TeoriaValoresExtremos
from eventos.classificador_tempestade import ClassificadorTempestade
from eventos.risco_enchente import AnaliseRiscoEnchente

# Visualização
from visualizacao.plot_series_temporais import PlotadorSeries
from visualizacao.plot_distribuicoes import PlotadorDistribuicoes
from visualizacao.plot_correlacao import PlotadorCorrelacao
from visualizacao.plot_previsoes import PlotadorPrevisoes

logger = configurar_logger("SimulacaoTempestades")

def main():
    logger.info("Iniciando Simulação Completa de Previsão de Tempestades no Paraná...")
    
    # 1. Carregar Dados
    df = carregar_dados_climaticos()
    logger.info(f"Dados carregados: {df.shape[0]} registros de {df['data'].min().date()} a {df['data'].max().date()}")
    
    # Criar diretório de saída
    os.makedirs(config.DIRETORIO_SAIDA, exist_ok=True)
    
    # 2. Análise Exploratória e Gráficos Iniciais (Dados Reais/Simulados)
    logger.info("Gerando gráficos exploratórios...")
    
    # Gráfico 1: Temperatura ao longo do tempo
    PlotadorSeries.plotar_evolucao_temporal(df, 'data', 'temperatura', 'Evolução da Temperatura no Paraná (1990-2025)', '01_evolucao_temperatura.png')
    
    # Gráfico 2: Precipitação
    PlotadorSeries.plotar_evolucao_temporal(df, 'data', 'precipitacao', 'Precipitação Diária', '02_precipitacao_diaria.png')
    
    # Gráfico 3: Histograma de Vento
    PlotadorDistribuicoes.plotar_histograma_kde(df['velocidade_vento'], 'Distribuição da Velocidade do Vento', '03_dist_vento.png')
    
    # Gráfico 4: Matriz de Correlação
    corr = df[['temperatura', 'precipitacao', 'velocidade_vento', 'umidade', 'pressao']].corr()
    PlotadorCorrelacao.plotar_heatmap(corr, 'Matriz de Correlação Climática', '04_correlacao.png')
    
    # Gráfico 5: Decomposição de Fourier (Precipitação)
    freqs, amps = AnaliseFourier.identificar_frequencias(df['precipitacao'].values)
    plt.figure(figsize=(10, 5))
    plt.plot(freqs[:50], amps[:50])
    plt.title('Espectro de Frequência da Precipitação (Fourier)')
    plt.xlabel('Frequência (ciclos/dia)')
    plt.ylabel('Amplitude')
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '05_fourier_precipitacao.png'))
    plt.close()

    # 3. Modelagem EDE (Simulações Futuras)
    logger.info("Executando simulações estocásticas (EDE/SDE)...")
    t_futuro = 2.0 # 2 anos à frente
    dt = 1/365.0
    
    # Simulação 1: Temperatura com Ornstein-Uhlenbeck
    ou = OrnsteinUhlenbeck(theta=0.5, mu=20, sigma=2, t_max=t_futuro, dt=dt, x0=df['temperatura'].iloc[-1])
    t_ou, sim_temp = ou.simular_euler(num_caminhos=50)
    # Gráfico 6
    PlotadorPrevisoes.plotar_caminhos_monte_carlo(t_ou, sim_temp, 'Simulação Estocástica de Temperatura (Ornstein-Uhlenbeck)', '06_simulacao_temperatura_ou.png')
    
    # Simulação 2: Precipitação com Browniano Geométrico (simplificado, pois precipitação tem zeros)
    # Usando soma acumulada para ver acumulo anual potencial ou algo assim, ou adaptando
    # Vamos usar Salto-Difusão para simular eventos extremos de chuva
    jd = SaltoDifusao(mu=0.01, sigma=0.2, lambda_salto=5, mu_salto=0.5, sigma_salto=0.3, t_max=t_futuro, dt=dt, s0=100) # s0 arbitrario índice pluviométrico
    t_jd, sim_chuva_extrema = jd.simular(num_caminhos=20)
    # Gráfico 7
    PlotadorPrevisoes.plotar_caminhos_monte_carlo(t_jd, sim_chuva_extrema, 'Simulação de Chuva Extrema (Salto-Difusão de Merton)', '07_simulacao_chuva_jd.png')
    
    # Simulação 3: Volatilidade do Vento com Heston
    heston = HestonModel(mu=0.01, kappa=2, theta=0.1, sigma=0.2, rho=-0.5, t_max=t_futuro, dt=dt, s0=100, v0=0.05)
    t_h, s_h, v_h = heston.simular(num_caminhos=20)
    # Gráfico 8 (Volatilidade)
    PlotadorPrevisoes.plotar_caminhos_monte_carlo(t_h, v_h, 'Volatilidade Estocástica do Vento (Modelo Heston)', '08_volatilidade_vento.png')
    
    # 4. Modelagem Séries Temporais (Previsão Determinística/Estatística)
    logger.info("Treinando modelos de Séries Temporais...")
    
    # ARIMA na Temperatura (Mensal para ser mais rápido e visualizável)
    df_mensal = df.set_index('data').resample('ME').mean()
    arima = ModeloARIMA(ordem=(1,1,1))
    arima.treinar(df_mensal['temperatura'])
    prev_arima = arima.prever(24) # 2 anos
    # Gráfico 9
    plt.figure(figsize=(10,6))
    plt.plot(df_mensal.index, df_mensal['temperatura'], label='Histórico')
    # Recriar datas futuras
    datas_fut = pd.date_range(start=df_mensal.index[-1], periods=25, freq='ME')[1:]
    plt.plot(datas_fut, prev_arima, label='Previsão ARIMA', color='red')
    plt.title('Previsão de Temperatura Mensal (ARIMA)')
    plt.legend()
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '09_previsao_arima.png'))
    plt.close()
    
    # Holt-Winters (Suavização Exponencial)
    hw = SuavizacaoExponencial(sazonalidade='add', periodos_sazonais=12)
    hw.treinar(df_mensal['temperatura'])
    prev_hw = hw.prever(24)
    # Gráfico 10
    plt.figure(figsize=(10,6))
    plt.plot(df_mensal.index[-60:], df_mensal['temperatura'][-60:], label='Histórico Recente') # Zoom
    plt.plot(datas_fut, prev_hw, label='Holt-Winters', color='green')
    plt.title('Previsão Holt-Winters (Curto Prazo)')
    plt.legend()
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '10_holt_winters.png'))
    plt.close()
    
    # Wavelets (Denoising)
    wt = TransformadaWavelet()
    sinal_limpo = wt.remover_ruido(df_mensal['velocidade_vento'].values)
    # Gráfico 11
    plt.figure(figsize=(10,5))
    plt.plot(df_mensal['velocidade_vento'].values, label='Original', alpha=0.5)
    plt.plot(sinal_limpo, label='Denoised (Wavelet)', color='orange')
    plt.title('Filtragem de Ruído no Vento com Wavelets')
    plt.legend()
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '11_wavelet_denoising.png'))
    plt.close()

    # 5. Modelos Lineares Avançados (Quantílica)
    logger.info("Aplicando Regressão Quantílica para Extremos...")
    # Tentar prever vento extremo baseado em temperatura e pressão
    X = df[['temperatura', 'pressao']].values
    y = df['velocidade_vento'].values
    rq95 = RegressaoQuantilica(quantil=0.95)
    rq95.treinar(X, y)
    y_pred_95 = rq95.prever(X)
    # Gráfico 12
    plt.figure(figsize=(10,6))
    plt.scatter(y, y_pred_95, alpha=0.3)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
    plt.xlabel('Vento Real')
    plt.ylabel('Vento Previsto (Quantil 95%)')
    plt.title('Regressão Quantílica: Estimativa de Extremos de Vento')
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '12_regressao_quantilica.png'))
    plt.close()

    # 6. Análise de Risco e Eventos
    logger.info("Calculando riscos de desastres...")
    calc_risco = AnaliseRiscoEnchente()
    riscos = [calc_risco.calcular_risco_imediato(p) for p in df['precipitacao'].rolling(7).sum().fillna(0)]
    # Gráfico 13
    plt.figure(figsize=(12,4))
    plt.plot(df['data'], riscos, color='purple')
    plt.axhline(0.5, color='red', linestyle='--', label='Risco Crítico')
    plt.title('Evolução do Risco de Enchentes (Série Histórica)')
    plt.legend()
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '13_risco_enchentes.png'))
    plt.close()

    # Gráficos adicionais para chegar a 20
    logger.info("Gerando gráficos complementares...")
    
    # 14. QQ-Plot Temperatura
    PlotadorDistribuicoes.plotar_qq_plot(df['temperatura'], 'QQ Plot Temperatura', '14_qq_temp.png')
    
    # 15. QQ-Plot Vento (Weibull idealmente, mas norm check)
    PlotadorDistribuicoes.plotar_qq_plot(df['velocidade_vento'], 'QQ Plot Vento', '15_qq_vento.png')
    
    # 16. Boxplot Sazonalidade Temperatura
    df['mes'] = df['data'].dt.month
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df, x='mes', y='temperatura')
    plt.title('Sazonalidade Mensal da Temperatura')
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '16_boxplot_temp_mensal.png'))
    plt.close()
    
    # 17. Boxplot Sazonalidade Chuva
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df, x='mes', y='precipitacao')
    plt.yscale('log') # Escala log para ver melhor outliers
    plt.title('Sazonalidade Mensal da Precipitação (Log)')
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '17_boxplot_precip_mensal.png'))
    plt.close()
    
    # 18. Teoria dos Valores Extremos (GEV Histograma)
    tve = TeoriaValoresExtremos()
    maximos_anuais = df.groupby(df['data'].dt.year)['precipitacao'].max().values
    params_gev = tve.ajustar_gev(maximos_anuais)
    # Plot simples da PDF ajustada vs histograma
    from scipy.stats import genextreme
    x = np.linspace(min(maximos_anuais), max(maximos_anuais)*1.5, 100)
    pdf = genextreme.pdf(x, params_gev['forma'], loc=params_gev['localizacao'], scale=params_gev['escala'])
    plt.figure(figsize=(8,6))
    plt.hist(maximos_anuais, density=True, alpha=0.6)
    plt.plot(x, pdf, 'r-', label='Ajuste GEV')
    plt.title('Ajuste GEV para Máximos Anuais de Chuva')
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '18_gev_ajuste.png'))
    plt.close()
    
    # 19. Dispersão Pressão x Vento
    plt.figure(figsize=(8,8))
    sns.scatterplot(data=df, x='pressao', y='velocidade_vento', alpha=0.1)
    plt.title('Relação Pressão vs Vento')
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '19_scatter_pressao_vento.png'))
    plt.close()
    
    # 20. Lag Plot (Autocorrelação visual)
    from pandas.plotting import lag_plot
    plt.figure(figsize=(6,6))
    lag_plot(df['temperatura'])
    plt.title('Lag Plot Temperatura (t vs t+1)')
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '20_lag_plot_temp.png'))
    plt.close()
    
    
    # Gerar README
    gerar_readme()
    logger.info("Simulação concluída com sucesso!")

    # --- NOVA ETAPA: SIMULAÇÃO AVANÇADA DE DESLIZAMENTOS (FULL PHYSICS) ---
    logger.info("Iniciando Modelagem Avançada de Deslizamentos (Richards 1D Estocástico + Diferenças Finitas)...")
    from eventos.deslizamento_estocastico import ModeloRichardsCompleto
    
    # Configuração da Malha e Tempo
    t_dias = 15
    dt_horas = 1.0 # Passo de 1 hora para estabilidade numérica
    num_nos = 50
    profundidade = 2000 # 2 metros
    
    # Perfil de Chuva (Interpolado para horas)
    ts_steps = int(t_dias * 24 / dt_horas)
    chuva_horaria = np.zeros(ts_steps)
    # Evento extremo no dia 5 (120 horas)
    chuva_horaria[120:144] = 20.0 # 20mm/h por 24h = 480mm (Catastrófico)
    
    modelo_richards = ModeloRichardsCompleto(t_max_dias=t_dias, dt_horas=dt_horas, num_nos=num_nos, profundidade_total_mm=profundidade)
    t_sim, z_sim, theta_map, fs_map = modelo_richards.simular(chuva_horaria)
    
    # Gráfico 21: Heatmap de Umidade do Solo (Espaço x Tempo)
    plt.figure(figsize=(12, 8))
    # Transpor para ter Z no eixo Y (invertido) e T no X
    plt.imshow(theta_map.T, aspect='auto', cmap='Spectral', origin='upper', 
               extent=[0, t_dias, profundidade, 0]) # Z=0 no topo
    plt.colorbar(label='Umidade Volumétrica (theta)')
    plt.xlabel('Tempo (dias)')
    plt.ylabel('Profundidade (mm)')
    plt.title('Perfil Espaço-Temporal de Infiltração (Equação de Richards)')
    plt.axvline(5.0, color='blue', linestyle='--', label='Início Chuva')
    plt.axvline(6.0, color='blue', linestyle='--', label='Fim Chuva')
    plt.legend()
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '21_dinamica_solo_deslizamento.png'))
    plt.close()
    
    # Gráfico 22: Fator de Segurança Mínimo ao Longo do Tempo
    fs_min_time = np.min(fs_map, axis=1) # Pior FS em qualquer profundidade a cada t
    fs_min_depth_idx = np.argmin(fs_map, axis=1)
    
    plt.figure(figsize=(12, 6))
    plt.plot(t_sim, fs_min_time, color='red', linewidth=2, label='FS Mínimo Global')
    plt.axhline(1.0, color='black', linestyle='--', linewidth=2, label='Ruptura (FS=1)')
    plt.fill_between(t_sim, 0, 1.0, color='red', alpha=0.2)
    plt.ylim(0, 3)
    plt.xlabel('Tempo (dias)')
    plt.ylabel('Fator de Segurança (FS)')
    plt.title('Estabilidade Global da Encosta (Pior Cenário)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(config.DIRETORIO_SAIDA, '22_fator_seguranca_deslizamento.png'))
    plt.close()
    
    logger.info("Modelagem rigorosa de Richards computada.")

def gerar_readme():

    conteudo = r"""
# Sistema Matemático Avançado de Previsão de Tempestades - Paraná

**Autor:** Luiz Tiago Wilcke  
**Período de Dados:** 1990 - 2025  
**Foco:** Tornados, Enchentes, Deslizamentos

## Visão Geral
Este projeto implementa um framework robusto para modelagem climática utilizando o estado da arte em matemática aplicada.

## Modelagem Matemática

O sistema utiliza um conjunto de equações diferenciais estocásticas e modelos estatísticos.

### 1. Dinâmica da Temperatura (Ornstein-Uhlenbeck)
A temperatura é modelada como um processo de reversão à média:

$$ dX_t = \theta (\mu - X_t) dt + \sigma dW_t $$

Onde:
- $\theta$: Velocidade de reversão
- $\mu$: Média de longo prazo
- $\sigma$: Volatilidade
- $dW_t$: Processo de Wiener (ruído branco gaussiano)

### 2. Precipitação Extrema (Salto-Difusão)
Para capturar eventos súbitos (tempestades), utilizamos um modelo de Salto-Difusão de Merton:

$$ \frac{dS_t}{S_t} = (\mu - \lambda k) dt + \sigma dW_t + dQ_t $$

Onde $dQ_t$ representa o processo de Poisson composto (saltos).

### 3. Volatilidade Estocástica (Heston)
A incerteza e turbulência do vento são modeladas pelo processo de Heston:

$$
\begin{cases}
dS_t = \mu S_t dt + \sqrt{\nu_t} S_t dW_t^S \\
d\nu_t = \kappa(\theta - \nu_t)dt + \xi \sqrt{\nu_t} dW_t^\nu
\end{cases}
$$

Com correlação $dW_t^S dW_t^\nu = \rho dt$.

### 4. Análise de Risco (Gumbel)
Para tempos de retorno de enchentes, usamos a distribuição de Valores Extremos (GEV/Gumbel):

$$ F(x) = \exp\left(-\exp\left(-\frac{x - \mu}{\beta}\right)\right) $$

## Resultados Gerados
O sistema gerou automaticamente 20 visualizações detalhadas na pasta `output/`, cobrindo:
1. Evolução temporal de parêmetros climáticos.
2. Análise espectral (Fourier) e Multiescala (Wavelets).
3. Simulações de Monte Carlo para cenários futuros (2026-2027).
4. Previsões determinísticas (ARIMA, Holt-Winters).
5. Mapas de risco e correlações.

## Execução
Para rodar a simulação novamente:
```bash
python simulacao_completa.py
```

"""
    with open('README.md', 'w') as f:
        f.write(conteudo)

if __name__ == "__main__":
    main()
