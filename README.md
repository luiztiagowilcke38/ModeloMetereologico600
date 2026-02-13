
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

### 5. Mecânica de Deslizamentos (Modelagem Física Rigorosa)
Abandonando simplificações de camadas, o sistema resolve numericamente a **Equação de Richards Estocástica 1D** usando Diferenças Finitas:

$$ \frac{\partial \theta}{\partial t} = \frac{\partial}{\partial z} \left[ D(\theta) \frac{\partial \theta}{\partial z} - K(\theta) \right] + \sigma(\theta) \frac{dW}{dt} $$

- **$K(\theta)$**: Condutividade Hidráulica (Modelo Mualem-Van Genuchten não-linear)
- **$D(\theta)$**: Difusividade Hidráulica
- **$dW$**: Ruído Branco Espaço-Temporal

O Fator de Segurança ($FS$) é calculado para cada nó da malha $z$ a cada passo de tempo $t$:

$$ FS(z,t) = \frac{c' + (\sigma_n(z) - u(z,t))\tan(\phi')}{\tau(z)} $$

A poro-pressão $u(z,t)$ é derivada diretamente da sucção matricial $\psi(\theta)$ calculada pela inversão da curva de retenção.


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

