"""
Dashboard Streamlit: Inferência Estatística e Comparação de Resultados (VIGITEL 2021)
Arquivo: dashboard-parametrizado-v3.py
"""

import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import streamlit as st
from pathlib import Path

# ==============================================================================
# CONFIGURAÇÃO DA PÁGINA STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Trabalho de Estatística - VIGITEL 2021",
    page_icon="📊",
    layout="wide"
)

# ==============================================================================
# TAREFA 1: CARREGAMENTO E PREPARAÇÃO DOS DADOS (COM CACHE)
# ==============================================================================
@st.cache_data
def carregar_dados(caminho_pop, caminho_amostra):
    """
    Lê os arquivos CSV da população e da amostra utilizando ponto-e-vírgula
    como separador e converte colunas numéricas caso contenham vírgula decimal.
    """
    df_pop = pd.read_csv(caminho_pop, sep=';')
    df_amostra = pd.read_csv(caminho_amostra, sep=';')

    for col in ['PesoKg', 'AlturaCm']:
        if df_pop[col].dtype == object:
            df_pop[col] = df_pop[col].str.replace(',', '.').astype(float)
        if df_amostra[col].dtype == object:
            df_amostra[col] = df_amostra[col].str.replace(',', '.').astype(float)

    return df_pop, df_amostra


# ==============================================================================
# TAREFA 2: FUNÇÕES AUXILIARES DE INFERÊNCIA ESTATÍSTICA PARAMETRIZÁVEIS
# ==============================================================================
def obter_descricao_direcao(tipo_teste):
    mapa = {
        'bilateral': ('diferente de', '!='),
        'unilateral_direita': ('maior que', '>'),
        'unilateral_esquerda': ('menor que', '<')
    }
    if tipo_teste not in mapa:
        raise ValueError("Tipo de teste inválido.")
    return mapa[tipo_teste]


def inferencia_proporcao(serie_pop, serie_amostra, valor_evento, p0, tipo_teste, alpha=0.05):
    N = len(serie_pop.dropna())
    sucessos_pop = int((serie_pop == valor_evento).sum())
    p_pop = sucessos_pop / N if N > 0 else 0.0

    n = len(serie_amostra.dropna())
    sucessos_amostra = int((serie_amostra == valor_evento).sum())
    p_hat = sucessos_amostra / n if n > 0 else 0.0

    cond_np0 = n * p0
    cond_nq0 = n * (1 - p0)
    condicao_atendida = (cond_np0 >= 5) and (cond_nq0 >= 5)

    nivel_confianca = (1 - alpha) * 100
    z_critico_ic = stats.norm.ppf(1 - alpha / 2)
    erro_padrao_ic = math.sqrt((p_hat * (1 - p_hat)) / n) if n > 0 else 0.0
    margem_erro = z_critico_ic * erro_padrao_ic
    ic_inf = p_hat - margem_erro
    ic_sup = p_hat + margem_erro

    erro_padrao_h0 = math.sqrt((p0 * (1 - p0)) / n) if (n > 0 and 0 < p0 < 1) else 0.0
    z_calc = (p_hat - p0) / erro_padrao_h0 if erro_padrao_h0 > 0 else 0.0

    desc_direcao, sinal_h1 = obter_descricao_direcao(tipo_teste)
    if tipo_teste == 'bilateral':
        valor_p = 2 * (1 - stats.norm.cdf(abs(z_calc)))
    elif tipo_teste == 'unilateral_direita':
        valor_p = 1 - stats.norm.cdf(z_calc)
    else:
        valor_p = stats.norm.cdf(z_calc)

    rejeita_h0 = valor_p < alpha

    return {
        'N': N, 'n': n,
        'sucessos_pop': sucessos_pop, 'p_pop': p_pop,
        'sucessos_amostra': sucessos_amostra, 'p_hat': p_hat,
        'p0': p0, 'tipo_teste': tipo_teste, 'sinal_h1': sinal_h1,
        'desc_direcao': desc_direcao,
        'cond_np0': cond_np0, 'cond_nq0': cond_nq0, 'condicao_atendida': condicao_atendida,
        'alpha': alpha, 'nivel_confianca': nivel_confianca,
        'ic_inf': ic_inf, 'ic_sup': ic_sup, 'margem_erro': margem_erro,
        'z_calc': z_calc, 'valor_p': valor_p, 'rejeita_h0': rejeita_h0
    }


def inferencia_media(serie_pop, serie_amostra, mu0, tipo_teste, alpha=0.05):
    dados_pop = serie_pop.dropna()
    N = len(dados_pop)
    mu_pop = float(dados_pop.mean()) if N > 0 else 0.0
    sigma_pop = float(dados_pop.std(ddof=0)) if N > 0 else 0.0

    dados_amostra = serie_amostra.dropna()
    n = len(dados_amostra)
    x_barra = float(dados_amostra.mean()) if n > 0 else 0.0
    s_amostra = float(dados_amostra.std(ddof=1)) if n > 1 else 0.0
    gl = max(n - 1, 1)

    condicao_atendida = n >= 30

    nivel_confianca = (1 - alpha) * 100
    t_critico_ic = stats.t.ppf(1 - alpha / 2, df=gl)
    erro_padrao = s_amostra / math.sqrt(n) if n > 0 else 0.0
    margem_erro = t_critico_ic * erro_padrao
    ic_inf = x_barra - margem_erro
    ic_sup = x_barra + margem_erro

    t_calc = (x_barra - mu0) / erro_padrao if erro_padrao > 0 else 0.0

    desc_direcao, sinal_h1 = obter_descricao_direcao(tipo_teste)
    if tipo_teste == 'bilateral':
        valor_p = 2 * (1 - stats.t.cdf(abs(t_calc), df=gl))
    elif tipo_teste == 'unilateral_direita':
        valor_p = 1 - stats.t.cdf(t_calc, df=gl)
    else:
        valor_p = stats.t.cdf(t_calc, df=gl)

    rejeita_h0 = valor_p < alpha

    return {
        'N': N, 'n': n, 'gl': gl,
        'mu_pop': mu_pop, 'sigma_pop': sigma_pop,
        'x_barra': x_barra, 's_amostra': s_amostra,
        'mu0': mu0, 'tipo_teste': tipo_teste, 'sinal_h1': sinal_h1,
        'desc_direcao': desc_direcao,
        'condicao_atendida': condicao_atendida,
        'alpha': alpha, 'nivel_confianca': nivel_confianca,
        'ic_inf': ic_inf, 'ic_sup': ic_sup, 'margem_erro': margem_erro,
        't_calc': t_calc, 'valor_p': valor_p, 'rejeita_h0': rejeita_h0
    }


def formatar_bloco_proporcao(res, nome_var, desc_evento, sujeito_hipotese, titulo_subsecao):
    decisao = "REJEITAR H0" if res['rejeita_h0'] else "NÃO REJEITAR H0"
    frase_h0 = (
        f"A proporção populacional de {sujeito_hipotese} é igual a "
        f"{res['p0']*100:.1f}% (não há alteração ou diferença em relação ao valor de referência)."
    )
    frase_h1 = (
        f"A proporção populacional de {sujeito_hipotese} é {res['desc_direcao']} "
        f"{res['p0']*100:.1f}%."
    )
    conclusao_texto = (
        f"Como o valor-p ({res['valor_p']:.4f}) é menor que o nível de significância "
        f"(alpha = {res['alpha']:.2f}), há evidências estatísticas suficientes para rejeitar "
        f"a hipótese nula e concluir que a proporção de {sujeito_hipotese} é {res['desc_direcao']} "
        f"{res['p0']*100:.1f}% (p {res['sinal_h1']} {res['p0']:.2f})."
        if res['rejeita_h0'] else
        f"Como o valor-p ({res['valor_p']:.4f}) é maior ou igual ao nível de significância "
        f"(alpha = {res['alpha']:.2f}), não há evidências estatísticas suficientes para rejeitar "
        f"a hipótese nula de que a proporção de {sujeito_hipotese} seja igual a "
        f"{res['p0']*100:.1f}% (p = {res['p0']:.2f})."
    )
    dentro_ic = "dentro" if (res['ic_inf'] <= res['p_pop'] <= res['ic_sup']) else "fora"
    diff_abs = abs(res['p_pop'] - res['p_hat'])
    nc_str = f"{res['nivel_confianca']:.0f}%"

    linhas = [
        f"\n{titulo_subsecao}",
        "-" * len(titulo_subsecao),
        "e.1) Variável Qualitativa e Condições de Aplicação:",
        f"     - Atributo: {nome_var} | Evento: {desc_evento}",
        f"     - Amostra (n = {res['n']}): n * p0 = {res['cond_np0']:.2f} e n * (1 - p0) = {res['cond_nq0']:.2f} "
        f"({'atende >= 5' if res['condicao_atendida'] else 'não atende >= 5'}).",
        "",
        "e.2) Formulação Clara das Hipóteses:",
        f"     - Hipótese Nula (H0): p = {res['p0']:.2f} ({res['p0']*100:.1f}%)",
        f"       Significado de H0: {frase_h0}",
        f"     - Hipótese Alternativa (H1): p {res['sinal_h1']} {res['p0']:.2f} ({res['p0']*100:.1f}%)",
        f"       Significado de H1: {frase_h1}",
        "",
        f"e.3) Estimação por Intervalo de Confiança ({nc_str}):",
        f"     - Proporção amostral (p_chapéu): {res['p_hat']:.4f} ({res['p_hat']*100:.2f}%) [{res['sucessos_amostra']}/{res['n']}]",
        f"     - Margem de erro: +/- {res['margem_erro']:.4f} ({res['margem_erro']*100:.2f} pontos percentuais)",
        f"     - IC ({nc_str}): [{res['ic_inf']:.4f} ; {res['ic_sup']:.4f}] ou [{res['ic_inf']*100:.2f}% ; {res['ic_sup']*100:.2f}%]",
        "",
        "e.4 e e.5) Teste de Hipótese (Teste Z para Proporção):",
        f"     - Nível de significância (alpha): {res['alpha']:.2f} ({res['alpha']*100:.0f}%) | Z_calc = {res['z_calc']:.4f} | Valor-p = {res['valor_p']:.4f}",
        f"     - Decisão estatística: {decisao}",
        f"     - Conclusão: {conclusao_texto}",
        "",
        "e.6) Comparação entre População e Amostra:",
        f"     - Proporção populacional real (p): {res['p_pop']:.4f} ({res['p_pop']*100:.2f}%) [{res['sucessos_pop']}/{res['N']}]",
        f"     - Diferença absoluta |p - p_chapéu|: {diff_abs:.4f} ({diff_abs*100:.2f} pontos percentuais)",
        f"     - Interpretação: O parâmetro populacional ({res['p_pop']*100:.2f}%) está {dentro_ic} do IC ({nc_str}) amostral."
    ]
    return "\n".join(linhas)


def formatar_bloco_media(res, nome_var, descricao_medida, unidade, titulo_subsecao):
    decisao = "REJEITAR H0" if res['rejeita_h0'] else "NÃO REJEITAR H0"
    frase_h0 = (
        f"A média populacional de {descricao_medida} é igual a "
        f"{res['mu0']:.2f} {unidade} (não há diferença em relação ao valor de referência)."
    )
    frase_h1 = (
        f"A média populacional de {descricao_medida} é {res['desc_direcao']} "
        f"{res['mu0']:.2f} {unidade}."
    )
    conclusao_texto = (
        f"Como o valor-p ({res['valor_p']:.4f}) é menor que o nível de significância "
        f"(alpha = {res['alpha']:.2f}), há evidências estatísticas suficientes para rejeitar "
        f"a hipótese nula e concluir que a média de {descricao_medida} é {res['desc_direcao']} "
        f"{res['mu0']:.2f} {unidade} (mu {res['sinal_h1']} {res['mu0']:.2f} {unidade})."
        if res['rejeita_h0'] else
        f"Como o valor-p ({res['valor_p']:.4f}) é maior ou igual ao nível de significância "
        f"(alpha = {res['alpha']:.2f}), não há evidências estatísticas suficientes para rejeitar "
        f"a hipótese nula de que a média de {descricao_medida} seja igual a "
        f"{res['mu0']:.2f} {unidade} (mu = {res['mu0']:.2f} {unidade})."
    )
    dentro_ic = "dentro" if (res['ic_inf'] <= res['mu_pop'] <= res['ic_sup']) else "fora"
    diff_abs = abs(res['mu_pop'] - res['x_barra'])
    nc_str = f"{res['nivel_confianca']:.0f}%"

    linhas = [
        f"\n{titulo_subsecao}",
        "-" * len(titulo_subsecao),
        "f.1) Variável Quantitativa e Condições de Aplicação:",
        f"     - Atributo: {nome_var} ({unidade}) | Amostra n = {res['n']} ({'n >= 30, aplica-se TCL' if res['condicao_atendida'] else 'n < 30'})",
        f"     - Distribuição utilizada: Teste t de Student com {res['gl']} graus de liberdade.",
        "",
        "f.2) Formulação Clara das Hipóteses:",
        f"     - Hipótese Nula (H0): mu = {res['mu0']:.2f} {unidade}",
        f"       Significado de H0: {frase_h0}",
        f"     - Hipótese Alternativa (H1): mu {res['sinal_h1']} {res['mu0']:.2f} {unidade}",
        f"       Significado de H1: {frase_h1}",
        "",
        f"f.3) Estimação por Intervalo de Confiança ({nc_str}):",
        f"     - Média amostral (x_barra): {res['x_barra']:.2f} {unidade} | Desvio padrão amostral (s): {res['s_amostra']:.2f} {unidade}",
        f"     - Margem de erro: +/- {res['margem_erro']:.2f} {unidade}",
        f"     - IC ({nc_str}): [{res['ic_inf']:.2f} {unidade} ; {res['ic_sup']:.2f} {unidade}]",
        "",
        "f.4 e f.5) Teste de Hipótese (Teste t de Student para Média):",
        f"     - Nível de significância (alpha): {res['alpha']:.2f} ({res['alpha']*100:.0f}%) | t_calc = {res['t_calc']:.4f} | Valor-p = {res['valor_p']:.4f}",
        f"     - Decisão estatística: {decisao}",
        f"     - Conclusão: {conclusao_texto}",
        "",
        "f.6) Comparação entre População e Amostra:",
        f"     - Média populacional real (mu): {res['mu_pop']:.2f} {unidade} (Desvio padrão sigma = {res['sigma_pop']:.2f} {unidade})",
        f"     - Diferença absoluta |mu - x_barra|: {diff_abs:.2f} {unidade}",
        f"     - Interpretação: A média populacional ({res['mu_pop']:.2f} {unidade}) está {dentro_ic} do IC ({nc_str}) amostral."
    ]
    return "\n".join(linhas)


def gerar_texto_relatorio(res_prop_uni, res_prop_bi, res_med_uni, res_med_bi):
    """Gera e retorna a string completa do relatório explicativo totalmente parametrizado."""
    ic_p_uni = "Sim" if res_prop_uni['ic_inf'] <= res_prop_uni['p_pop'] <= res_prop_uni['ic_sup'] else "Não"
    ic_p_bi  = "Sim" if res_prop_bi['ic_inf']  <= res_prop_bi['p_pop']  <= res_prop_bi['ic_sup']  else "Não"
    ic_m_uni = "Sim" if res_med_uni['ic_inf']  <= res_med_uni['mu_pop']  <= res_med_uni['ic_sup']  else "Não"
    ic_m_bi  = "Sim" if res_med_bi['ic_inf']   <= res_med_bi['mu_pop']   <= res_med_bi['ic_sup']   else "Não"

    total_no_ic = sum(x == "Sim" for x in [ic_p_uni, ic_p_bi, ic_m_uni, ic_m_bi])
    N_total = res_prop_uni['N']
    n_total = res_prop_uni['n']
    perc_amostra = (n_total / N_total * 100) if N_total > 0 else 0.0
    alpha_pct = res_prop_uni['alpha'] * 100
    conf_pct = res_prop_uni['nivel_confianca']
    z_crit = stats.norm.ppf(1 - res_prop_uni['alpha'] / 2)
    margem_erro_max_pct = (z_crit * math.sqrt(0.25 / n_total) * 100) if n_total > 0 else 0.0

    bloco_prop_1 = formatar_bloco_proporcao(
        res_prop_uni,
        nome_var="AtividadeFisica (1 = Sim, 2 = Não)",
        desc_evento="Indivíduos que praticam atividade física (AtividadeFisica == 1)",
        sujeito_hipotese="indivíduos que praticam atividade física",
        titulo_subsecao="1.1) Teste de Hipótese para Proporção - Atividade Física"
    )
    bloco_prop_2 = formatar_bloco_proporcao(
        res_prop_bi,
        nome_var="PressaoAlta (1 = Sim, 2 = Não)",
        desc_evento="Indivíduos com diagnóstico de pressão alta (PressaoAlta == 1)",
        sujeito_hipotese="indivíduos com diagnóstico de pressão alta",
        titulo_subsecao="1.2) Teste de Hipótese para Proporção - Pressão Alta"
    )
    bloco_med_1 = formatar_bloco_media(
        res_med_uni,
        nome_var="PesoKg",
        descricao_medida="peso corporal dos homens entrevistados",
        unidade="kg",
        titulo_subsecao="2.1) Teste de Hipótese para Média - Peso Corporal (PesoKg)"
    )
    bloco_med_2 = formatar_bloco_media(
        res_med_bi,
        nome_var="AlturaCm",
        descricao_medida="altura dos homens entrevistados",
        unidade="cm",
        titulo_subsecao="2.2) Teste de Hipótese para Média - Altura (AlturaCm)"
    )

    linhas = [
        "================================================================================",
        "RELATÓRIO DE ESTATÍSTICA: INFERÊNCIA ESTATÍSTICA E COMPARAÇÃO DE RESULTADOS",
        f"Base de Dados: VIGITEL 2021 (População N = {N_total} | Amostra n = {n_total} [{perc_amostra:.2f}%])",
        f"Nível de Confiança: {conf_pct:.0f}% | Nível de Significância (alpha): {alpha_pct:.0f}%",
        "================================================================================",
        "",
        "SEÇÃO 1: INFERÊNCIA PARA PARÂMETRO DE PROPORÇÃO",
        bloco_prop_1,
        bloco_prop_2,
        "",
        "================================================================================",
        "SEÇÃO 2: INFERÊNCIA PARA PARÂMETRO DE MÉDIA",
        bloco_med_1,
        bloco_med_2,
        "",
        "================================================================================",
        "SEÇÃO 3: COMPARAÇÃO E INTERPRETAÇÃO GERAL DOS RESULTADOS",
        "",
        "g.1) Parâmetros Populacionais vs. Estimativas Amostrais:",
        "+---------------------+------------+------------+------------+-----------------+--------+",
        f"| Atributo            | População  | Amostra    | Diferença  | IC ({conf_pct:.0f}%)        | No IC? |",
        "+---------------------+------------+------------+------------+-----------------+--------+",
        f"| Ativ. Física (p)    | {res_prop_uni['p_pop']:10.4f} | {res_prop_uni['p_hat']:10.4f} | {abs(res_prop_uni['p_pop']-res_prop_uni['p_hat']):10.4f} | [{res_prop_uni['ic_inf']:.2f} ; {res_prop_uni['ic_sup']:.2f}] | {ic_p_uni:<6} |",
        f"| Pressão Alta (p)    | {res_prop_bi['p_pop']:10.4f} | {res_prop_bi['p_hat']:10.4f} | {abs(res_prop_bi['p_pop']-res_prop_bi['p_hat']):10.4f} | [{res_prop_bi['ic_inf']:.2f} ; {res_prop_bi['ic_sup']:.2f}] | {ic_p_bi:<6} |",
        f"| Peso Corporal (kg)  | {res_med_uni['mu_pop']:10.2f} | {res_med_uni['x_barra']:10.2f} | {abs(res_med_uni['mu_pop']-res_med_uni['x_barra']):10.2f} | [{res_med_uni['ic_inf']:.1f} ; {res_med_uni['ic_sup']:.1f}] | {ic_m_uni:<6} |",
        f"| Altura (cm)         | {res_med_bi['mu_pop']:10.2f} | {res_med_bi['x_barra']:10.2f} | {abs(res_med_bi['mu_pop']-res_med_bi['x_barra']):10.2f} | [{res_med_bi['ic_inf']:.1f} ; {res_med_bi['ic_sup']:.1f}] | {ic_m_bi:<6} |",
        "+---------------------+------------+------------+------------+-----------------+--------+",
        f"* Síntese: Dos 4 parâmetros avaliados, {total_no_ic} foram capturados pelo IC ({conf_pct:.0f}%) da amostra (n = {n_total} de N = {N_total}).",
        "",
        "g.2) Estimativas Pontuais vs. Intervalos de Confiança (IC):",
        "     * Estimativa Pontual: Valor único calculado na amostra, sujeito ao erro amostral.",
        f"     * Intervalo de Confiança ({conf_pct:.0f}%): Faixa de valores plausíveis que contém o parâmetro real em {conf_pct:.0f}% das amostras possíveis.",
        "",
        "g.3) Interpretação dos Testes de Hipóteses:",
        f"     * Unilateral: Testa desvio em uma única direção (alpha = {alpha_pct:.0f}% concentrado em 1 cauda).",
        f"     * Bilateral: Testa diferença para mais ou para menos (alpha/2 = {alpha_pct/2:.1f}% em cada cauda).",
        "     * Validação Real: Conhecer a população permite verificar acertos ou erros (Tipo I: rejeitar H0 verdadeira; Tipo II: não rejeitar H0 falsa).",
        "",
        "g.4) Limitações e Variabilidade Amostral:",
        f"     * Variabilidade Amostral: Outra amostra de n = {n_total} geraria estimativas ligeiramente diferentes.",
        f"     * Margem de Erro Máxima (~{margem_erro_max_pct:.2f}% para p = 0,50): Adequada para visão geral, mas limita detecção de diferenças muito sutis.",
        "     * Ponderação (Rake): Cálculo direto sobre Amostra Aleatória Simples (AAS), sem pesos pós-estratificação.",
        "================================================================================"
    ]
    return "\n".join(linhas)


# ==============================================================================
# TAREFA 3: FUNÇÃO AUXILIAR PARA ESTATÍSTICAS E GRÁFICOS (ABAS 2 E 3)
# ==============================================================================
def exibir_estatisticas_e_graficos(df, titulo_conjunto, is_populacao=True):
    """
    Exibe estatísticas descritivas básicas e gráficos adequados (histogramas com
    curva normal teórica para variáveis contínuas e gráficos de barras para
    variáveis categóricas).
    """
    st.subheader(f"Estatísticas Descritivas - {titulo_conjunto}")

    # 1. Tabela de Estatísticas Básicas para Variáveis Contínuas (PesoKg e AlturaCm)
    st.markdown("#### 1. Variáveis Contínuas (`PesoKg` e `AlturaCm`)")
    ddof = 0 if is_populacao else 1
    rotulo_media = "Média (μ)" if is_populacao else "Média (x̄)"
    rotulo_dp = "Desvio Padrão (σ)" if is_populacao else "Desvio Padrão (s)"

    stats_cont = {}
    for col, nome_exib in [('PesoKg', 'Peso (kg)'), ('AlturaCm', 'Altura (cm)')]:
        serie = df[col].dropna()
        stats_cont[nome_exib] = {
            'Tamanho (N/n)': int(len(serie)),
            rotulo_media: round(serie.mean(), 2),
            'Mediana': round(serie.median(), 2),
            rotulo_dp: round(serie.std(ddof=ddof), 2),
            'Mínimo': round(serie.min(), 2),
            '1º Quartil (Q1)': round(serie.quantile(0.25), 2),
            '3º Quartil (Q3)': round(serie.quantile(0.75), 2),
            'Máximo': round(serie.max(), 2),
        }
    st.dataframe(pd.DataFrame(stats_cont), use_container_width=True)

    # Gráficos: Histogramas com Curva Normal Teórica
    col_g1, col_g2 = st.columns(2)
    configs_hist = [
        ('PesoKg', 'Peso (kg)', col_g1),
        ('AlturaCm', 'Altura (cm)', col_g2)
    ]

    for col_nome, descricao_var, container in configs_hist:
        with container:
            serie = df[col_nome].dropna()
            media_val = serie.mean()
            mediana_val = serie.median()
            desvio_val = serie.std(ddof=ddof)
            min_val = serie.min()
            max_val = serie.max()

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(
                serie,
                bins=20,
                density=True,
                color='#2b5c8f',
                edgecolor='black',
                alpha=0.75,
                label='Dados Observados'
            )

            x_vals = np.linspace(min_val, max_val, 200)
            pdf_normal = stats.norm.pdf(x_vals, loc=media_val, scale=desvio_val)
            ax.plot(
                x_vals,
                pdf_normal,
                color='darkorange',
                linewidth=2,
                label='Curva Normal Teórica'
            )

            ax.axvline(
                media_val,
                color='red',
                linestyle='--',
                linewidth=1.3,
                label=f'Média: {media_val:.1f}'
            )
            ax.axvline(
                mediana_val,
                color='green',
                linestyle='-',
                linewidth=1.3,
                label=f'Mediana: {mediana_val:.1f}'
            )

            ax.set_title(f'Histograma vs Curva Normal ({titulo_conjunto}) - {descricao_var}', fontsize=10, fontweight='bold')
            ax.set_xlabel(descricao_var)
            ax.set_ylabel('Densidade')
            ax.legend(fontsize=8)
            ax.grid(axis='y', linestyle=':', alpha=0.6)
            st.pyplot(fig)
            plt.close(fig)

    st.divider()

    # 2. Tabela e Gráficos de Barras para Variáveis Categóricas (AtividadeFisica e PressaoAlta)
    st.markdown("#### 2. Variáveis Categóricas (`AtividadeFisica` e `PressaoAlta`)")
    col_c1, col_c2 = st.columns(2)

    configs_cat = [
        ('AtividadeFisica', 'Prática de Atividade Física', col_c1, ['#1f77b4', '#ff7f0e']),
        ('PressaoAlta', 'Diagnóstico de Pressão Alta', col_c2, ['#d62728', '#2ca02c'])
    ]

    for col_nome, titulo_var, container, cores in configs_cat:
        with container:
            serie = df[col_nome].dropna()
            contagem = serie.value_counts().reindex([1, 2], fill_value=0)
            proporcao = (contagem / len(serie)) * 100

            df_freq = pd.DataFrame({
                'Categoria': ['1 - Sim', '2 - Não'],
                'Frequência Absoluta': contagem.values,
                'Proporção (%)': proporcao.round(2).values
            })
            st.markdown(f"**{titulo_var} (`{col_nome}`)**")
            st.dataframe(df_freq, hide_index=True, use_container_width=True)

            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            barras = ax.bar(['1 - Sim', '2 - Não'], proporcao.values, color=cores, width=0.5)
            ax.set_title(f'{titulo_var} ({titulo_conjunto})')
            ax.set_ylabel('Percentual (%)')
            ax.set_ylim(0, 100)
            ax.grid(axis='y', linestyle=':', alpha=0.6)
            for barra, pct, abs_val in zip(barras, proporcao.values, contagem.values):
                texto_rotulo = f"{pct:.2f}%\n({abs_val})"
                ax.text(
                    barra.get_x() + barra.get_width() / 2,
                    barra.get_height() + 2,
                    texto_rotulo,
                    ha='center', va='bottom', fontsize=9, fontweight='bold'
                )
            st.pyplot(fig)
            plt.close(fig)


# ==============================================================================
# TAREFA 4: NAVEGAÇÃO E ESTRUTURA DAS PÁGINAS DO DASHBOARD
# ==============================================================================
ABAS = [
    "🏠 Página Inicial",
    "1️⃣ Base de Dados",
    "2️⃣ População",
    "3️⃣ Amostra",
    "4️⃣ Inferência",
    "5️⃣ Conclusões"
]

if 'aba_ativa' not in st.session_state:
    st.session_state['aba_ativa'] = ABAS[0]


def ir_para_aba(nome_aba):
    st.session_state['aba_ativa'] = nome_aba


# Barra lateral sincronizada com os botões da página inicial
st.sidebar.title("Seções")
aba_selecionada = st.sidebar.radio(
    "Selecione:",
    ABAS,
    index=ABAS.index(st.session_state['aba_ativa'])
)
if aba_selecionada != st.session_state['aba_ativa']:
    st.session_state['aba_ativa'] = aba_selecionada
    st.rerun()

# Carregamento dos arquivos CSV
BASE = Path(__file__).parent
ARQUIVO_POPULACAO = BASE / "pop.csv"
ARQUIVO_AMOSTRA = BASE / "amo.csv"

dados_carregados = False
try:
    df_pop, df_amostra = carregar_dados(ARQUIVO_POPULACAO, ARQUIVO_AMOSTRA)
    dados_carregados = True
except FileNotFoundError:
    st.sidebar.warning("Arquivos CSV padrão não encontrados na pasta atual. Faça upload abaixo se necessário.")
    up_pop = st.sidebar.file_uploader("Upload População (.csv)", type=["csv"])
    up_amo = st.sidebar.file_uploader("Upload Amostra (.csv)", type=["csv"])
    if up_pop is not None and up_amo is not None:
        df_pop, df_amostra = carregar_dados(up_pop, up_amo)
        dados_carregados = True

# Totais obtidos dinamicamente a partir dos arquivos pop.csv e amo.csv
total_pop = len(df_pop) if dados_carregados else 0
total_amo = len(df_amostra) if dados_carregados else 0
perc_amostra = (total_amo / total_pop * 100) if total_pop > 0 else 0.0

# Parâmetros padrão de inferência armazenados em session_state
DEFAULTS_INF = {
    'inf_alpha': 0.05,
    'inf_p0_af': 0.45,
    'inf_tipo_af': 'unilateral_direita',
    'inf_p0_pa': 0.30,
    'inf_tipo_pa': 'bilateral',
    'inf_mu0_peso': 72.0,
    'inf_tipo_peso': 'unilateral_direita',
    'inf_mu0_alt': 165.0,
    'inf_tipo_alt': 'bilateral',
}
for k, v in DEFAULTS_INF.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==============================================================================
# RENDERIZAÇÃO DE CADA PÁGINA / ABA
# ==============================================================================
pagina = st.session_state['aba_ativa']

# ------------------------------------------------------------------------------
# PÁGINA INICIAL
# ------------------------------------------------------------------------------
if pagina == ABAS[0]:
    st.title("📊 Inferência Estatística e Comparação de Resultados")
    st.markdown("### Trabalho Prático da Disciplina de Estatística — Base de Dados VIGITEL 2021")

    if not dados_carregados:
        st.error("Os arquivos `pop.csv` e `amo.csv` não foram encontrados. Faça o upload na barra lateral para exibir os dados.")
    else:
        conf_inicial = (1 - st.session_state['inf_alpha']) * 100
        st.info(
            f"""
            **Apresentação do Trabalho:**
            Este dashboard interativo apresenta os resultados das análises estatísticas descritivas e
            inferenciais realizadas sobre a base de dados **VIGITEL 2021** (Vigilância de Fatores de Risco
            e Proteção para Doenças Crônicas por Inquérito Telefônico).

            Como os dados completos da população (**N = {total_pop}** registros limpos) estão disponíveis,
            calculamos diretamente os parâmetros populacionais reais ($p$, $\mu$, $\sigma$) e os comparamos
            com as estimativas pontuais, intervalos de confiança ({conf_inicial:.0f}%) e testes de hipóteses unilaterais
            e bilaterais obtidos a partir de uma Amostra Aleatória Simples (**n = {total_amo}**).
            """
        )

    st.markdown("#### Acesso Rápido às Abas do Trabalho")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("1️⃣ Base de Dados e Coleta (AAS)", use_container_width=True):
            ir_para_aba(ABAS[1])
            st.rerun()
        if st.button("4️⃣ Inferência e Relatório Final", use_container_width=True):
            ir_para_aba(ABAS[4])
            st.rerun()
    with col2:
        if st.button("2️⃣ Estatísticas da População", use_container_width=True):
            ir_para_aba(ABAS[2])
            st.rerun()
        if st.button("5️⃣ Síntese e Conclusões", use_container_width=True):
            ir_para_aba(ABAS[5])
            st.rerun()
    with col3:
        if st.button("3️⃣ Estatísticas da Amostra", use_container_width=True):
            ir_para_aba(ABAS[3])
            st.rerun()

# ------------------------------------------------------------------------------
# ABA 1: BASE DE DADOS E AMOSTRAGEM ALEATÓRIA SIMPLES (AAS)
# ------------------------------------------------------------------------------
elif pagina == ABAS[1]:
    st.title("1️⃣ Base de Dados Utilizada e Metodologia de Amostragem")

    texto_N = f"`{total_pop}`" if dados_carregados else "`N (aguardando arquivo pop.csv)`"
    texto_n = f"**{total_amo} indivíduos**" if dados_carregados else "**n indivíduos (aguardando arquivo amo.csv)**"

    st.markdown(f"""
    ### 1. Sobre a Base de Dados: VIGITEL 2021
    O **VIGITEL** (*Vigilância de Fatores de Risco e Proteção para Doenças Crônicas por Inquérito Telefônico*)
    é um inquérito epidemiológico realizado anualmente pelo Ministério da Saúde nas capitais dos 26 estados
    brasileiros e no Distrito Federal. O objetivo é monitorar a frequência e a distribuição dos principais
    determinantes das doenças crônicas não transmissíveis (DCNT) na população adulta brasileira.

    * **Tamanho da População ($N$):** {texto_N} registros válidos após limpeza e tratamento.
    * **Separador de Campos:** Ponto-e-vírgula (`;`)
    * **Site:** https://www.gov.br/saude/pt-br/composicao/svsa/inqueritos-de-saude/vigitel
    * **Base de dados:** https://svs.aids.gov.br/daent/cgdnt/vigitel/vigitel-2021-peso-rake.zip
    * **Dicionário de dados:** https://svs.aids.gov.br/daent/cgdnt/vigitel/dicionario-vigitel-2021.xls
    * **Somente homens.**

    ### 2. Atributos Selecionados para o Estudo
    Foram analisados somente homens (em função da distribuição normal) em quatro atributos principais:
    1. **`PesoKg`** *(Contínuo - float)*: Peso corporal informado pelo entrevistado, em quilogramas (kg).
    2. **`AlturaCm`** *(Contínuo - int)*: Altura informada pelo entrevistado, em centímetros (cm).
    3. **`AtividadeFisica`** *(Categórico - int)*: Prática de atividade física (`1 = Sim`, `2 = Não`).
    4. **`PressaoAlta`** *(Categórico - int)*: Diagnóstico médico prévio de hipertensão arterial (`1 = Sim`, `2 = Não`).

    ### 3. Coleta da Amostra: Amostragem Aleatória Simples (AAS)
    A amostra utilizada foi extraída por meio de **Amostragem Aleatória Simples (AAS)** sem
    reposição a partir da população de {total_pop if dados_carregados else 'N'} indivíduos.
    Nesse método probabilístico, todos os elementos da população possuem exatamente a **mesma probabilidade**
    de serem selecionados para compor a amostra.

    * **Nível de Confiança:** 95% ($Z = 1,96$)
    * **Margem de Erro ($e$):** 5% ($0,05$)
    * **Tamanho da Amostra ($n$):** {texto_n}, dimensionado pela fórmula de amostragem para populações finitas:
    """)

# ------------------------------------------------------------------------------
# ABA 2: ESTATÍSTICAS BÁSICAS E GRÁFICOS DA POPULAÇÃO
# ------------------------------------------------------------------------------
elif pagina == ABAS[2]:
    if not dados_carregados:
        st.title("2️⃣ Análise Exploratória da População")
        st.error("Os arquivos CSV não foram carregados. Verifique o diretório ou faça upload na barra lateral.")
    else:
        st.title(f"2️⃣ Análise Exploratória da População (N = {total_pop})")
        exibir_estatisticas_e_graficos(df_pop, titulo_conjunto="População (VIGITEL 2021)", is_populacao=True)

# ------------------------------------------------------------------------------
# ABA 3: ESTATÍSTICAS BÁSICAS E GRÁFICOS DA AMOSTRA
# ------------------------------------------------------------------------------
elif pagina == ABAS[3]:
    if not dados_carregados:
        st.title("3️⃣ Análise Exploratória da Amostra Coletada")
        st.error("Os arquivos CSV não foram carregados. Verifique o diretório ou faça upload na barra lateral.")
    else:
        st.title(f"3️⃣ Análise Exploratória da Amostra Coletada (AAS, n = {total_amo})")
        exibir_estatisticas_e_graficos(df_amostra, titulo_conjunto=f"Amostra AAS (n = {total_amo})", is_populacao=False)

# ------------------------------------------------------------------------------
# ABA 4: EXECUÇÃO DO PROGRAMA DE INFERÊNCIA E RELATÓRIO FINAL
# ------------------------------------------------------------------------------
elif pagina == ABAS[4]:
    st.title("4️⃣ Inferência Estatística e Relatório Final")
    if not dados_carregados:
        st.error("Os arquivos CSV não foram carregados. Verifique o diretório ou faça upload na barra lateral.")
    else:
        st.markdown(
            f"Configure os parâmetros de referência e o tipo de teste para calcular a inferência "
            f"sobre os dados carregados (**População N = {total_pop}** | **Amostra n = {total_amo}**):"
        )

        opcoes_teste = {
            'bilateral': 'Bilateral (!=)',
            'unilateral_direita': 'Unilateral à Direita (>)',
            'unilateral_esquerda': 'Unilateral à Esquerda (<)'
        }

        with st.expander("⚙️ Parâmetros dos Testes de Hipótese e Intervalos de Confiança", expanded=True):
            col_g, col_p1, col_p2 = st.columns([1, 1.2, 1.2])
            with col_g:
                alpha_sel = st.selectbox(
                    "Nível de Significância (α):",
                    options=[0.01, 0.05, 0.10],
                    index=[0.01, 0.05, 0.10].index(st.session_state['inf_alpha']),
                    format_func=lambda x: f"{x:.2f} ({x*100:.0f}%)"
                )
                st.session_state['inf_alpha'] = alpha_sel
                st.caption(f"Nível de Confiança: **{(1 - alpha_sel)*100:.0f}%**")

            with col_p1:
                st.markdown("**Proporção 1: Atividade Física (`== 1`)**")
                p0_af = st.number_input("Proporção de referência (p₀):", min_value=0.01, max_value=0.99, value=float(st.session_state['inf_p0_af']), step=0.01, key="in_p0_af")
                tipo_af = st.selectbox("Direção H₁ (Ativ. Física):", options=list(opcoes_teste.keys()), index=list(opcoes_teste.keys()).index(st.session_state['inf_tipo_af']), format_func=lambda k: opcoes_teste[k], key="in_tipo_af")
                st.session_state['inf_p0_af'] = p0_af
                st.session_state['inf_tipo_af'] = tipo_af

            with col_p2:
                st.markdown("**Proporção 2: Pressão Alta (`== 1`)**")
                p0_pa = st.number_input("Proporção de referência (p₀):", min_value=0.01, max_value=0.99, value=float(st.session_state['inf_p0_pa']), step=0.01, key="in_p0_pa")
                tipo_pa = st.selectbox("Direção H₁ (Pressão Alta):", options=list(opcoes_teste.keys()), index=list(opcoes_teste.keys()).index(st.session_state['inf_tipo_pa']), format_func=lambda k: opcoes_teste[k], key="in_tipo_pa")
                st.session_state['inf_p0_pa'] = p0_pa
                st.session_state['inf_tipo_pa'] = tipo_pa

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.markdown("**Média 1: Peso Corporal (`PesoKg`)**")
                mu0_peso = st.number_input("Média de referência μ₀ (kg):", min_value=30.0, max_value=150.0, value=float(st.session_state['inf_mu0_peso']), step=0.5, key="in_mu0_peso")
                tipo_peso = st.selectbox("Direção H₁ (Peso):", options=list(opcoes_teste.keys()), index=list(opcoes_teste.keys()).index(st.session_state['inf_tipo_peso']), format_func=lambda k: opcoes_teste[k], key="in_tipo_peso")
                st.session_state['inf_mu0_peso'] = mu0_peso
                st.session_state['inf_tipo_peso'] = tipo_peso

            with col_m2:
                st.markdown("**Média 2: Altura (`AlturaCm`)**")
                mu0_alt = st.number_input("Média de referência μ₀ (cm):", min_value=100.0, max_value=220.0, value=float(st.session_state['inf_mu0_alt']), step=0.5, key="in_mu0_alt")
                tipo_alt = st.selectbox("Direção H₁ (Altura):", options=list(opcoes_teste.keys()), index=list(opcoes_teste.keys()).index(st.session_state['inf_tipo_alt']), format_func=lambda k: opcoes_teste[k], key="in_tipo_alt")
                st.session_state['inf_mu0_alt'] = mu0_alt
                st.session_state['inf_tipo_alt'] = tipo_alt

        res_prop_unilateral = inferencia_proporcao(
            serie_pop=df_pop['AtividadeFisica'],
            serie_amostra=df_amostra['AtividadeFisica'],
            valor_evento=1,
            p0=p0_af,
            tipo_teste=tipo_af,
            alpha=alpha_sel
        )
        res_prop_bilateral = inferencia_proporcao(
            serie_pop=df_pop['PressaoAlta'],
            serie_amostra=df_amostra['PressaoAlta'],
            valor_evento=1,
            p0=p0_pa,
            tipo_teste=tipo_pa,
            alpha=alpha_sel
        )
        res_med_unilateral = inferencia_media(
            serie_pop=df_pop['PesoKg'],
            serie_amostra=df_amostra['PesoKg'],
            mu0=mu0_peso,
            tipo_teste=tipo_peso,
            alpha=alpha_sel
        )
        res_med_bilateral = inferencia_media(
            serie_pop=df_pop['AlturaCm'],
            serie_amostra=df_amostra['AlturaCm'],
            mu0=mu0_alt,
            tipo_teste=tipo_alt,
            alpha=alpha_sel
        )

        texto_relatorio = gerar_texto_relatorio(
            res_prop_uni=res_prop_unilateral,
            res_prop_bi=res_prop_bilateral,
            res_med_uni=res_med_unilateral,
            res_med_bi=res_med_bilateral
        )

        st.download_button(
            label="📥 Baixar Relatório Completo (.txt)",
            data=texto_relatorio,
            file_name="relatorio_inferencia_estatistica.txt",
            mime="text/plain"
        )

        st.markdown(
            """
            <style>
            div[data-testid="stCode"] pre,
            div[data-testid="stCode"] code {
                white-space: pre-wrap !important;
                word-wrap: break-word !important;
                overflow-wrap: break-word !important;
            }
            </style>
            """,
            unsafe_allow_html=True
        )
        st.code(texto_relatorio, language="text", wrap_lines=True)

# ------------------------------------------------------------------------------
# ABA 5: SÍNTESE VISUAL E CONCLUSÕES DA APRESENTAÇÃO
# ------------------------------------------------------------------------------
elif pagina == ABAS[5]:
    st.title("5️⃣ Síntese Comparativa e Conclusões do Estudo")
    if not dados_carregados:
        st.error("Os arquivos CSV não foram carregados. Verifique o diretório ou faça upload na barra lateral.")
    else:
        alpha_atual = st.session_state['inf_alpha']
        res_prop_uni = inferencia_proporcao(
            df_pop['AtividadeFisica'], df_amostra['AtividadeFisica'], 1,
            st.session_state['inf_p0_af'], st.session_state['inf_tipo_af'], alpha_atual
        )
        res_prop_bi = inferencia_proporcao(
            df_pop['PressaoAlta'], df_amostra['PressaoAlta'], 1,
            st.session_state['inf_p0_pa'], st.session_state['inf_tipo_pa'], alpha_atual
        )
        res_med_uni = inferencia_media(
            df_pop['PesoKg'], df_amostra['PesoKg'],
            st.session_state['inf_mu0_peso'], st.session_state['inf_tipo_peso'], alpha_atual
        )
        res_med_bi = inferencia_media(
            df_pop['AlturaCm'], df_amostra['AlturaCm'],
            st.session_state['inf_mu0_alt'], st.session_state['inf_tipo_alt'], alpha_atual
        )

        vars_verificadas = [
            ("Atividade Física", res_prop_uni['ic_inf'] <= res_prop_uni['p_pop'] <= res_prop_uni['ic_sup']),
            ("Pressão Alta", res_prop_bi['ic_inf'] <= res_prop_bi['p_pop'] <= res_prop_bi['ic_sup']),
            ("Peso Corporal", res_med_uni['ic_inf'] <= res_med_uni['mu_pop'] <= res_med_uni['ic_sup']),
            ("Altura", res_med_bi['ic_inf'] <= res_med_bi['mu_pop'] <= res_med_bi['ic_sup']),
        ]
        vars_capturadas = [nome for nome, ok in vars_verificadas if ok]

        def juntar_lista_pt(itens):
            if not itens:
                return ""
            if len(itens) == 1:
                return itens[0]
            return ", ".join(itens[:-1]) + " e " + itens[-1]

        conf_pct = (1 - alpha_atual) * 100
        alpha_pct = alpha_atual * 100

        if len(vars_capturadas) == len(vars_verificadas):
            frase_ic = (
                f"Ao nível de confiança de {conf_pct:.0f}%, nas variáveis de estudo "
                f"({juntar_lista_pt(vars_capturadas)}), os intervalos estimados capturaram o parâmetro real."
            )
        elif len(vars_capturadas) > 0:
            frase_ic = (
                f"Ao nível de confiança de {conf_pct:.0f}%, nas variáveis de estudo "
                f"({juntar_lista_pt(vars_capturadas)}), os intervalos estimados capturaram o parâmetro real."
            )
        else:
            frase_ic = (
                f"Ao nível de confiança de {conf_pct:.0f}%, nenhum dos intervalos estimados "
                f"capturou o parâmetro real."
            )

        def formatar_resumo_atributo(nome_atributo, metrica_label, hip_alt_str, res_dict):
            decisao_str = "rejeitou-se H₀" if res_dict['rejeita_h0'] else "não se rejeitou H₀"
            return (
                f"- **{nome_atributo} ({metrica_label}):** "
                f"Testou-se a hipótese alternativa *{hip_alt_str}* ao nível de significância de {alpha_pct:.0f}%. "
                f"O valor-p obtido foi {res_dict['valor_p']:.4f}. "
                f"Portanto, {decisao_str}."
            )

        resumo_af = formatar_resumo_atributo(
            "Atividade Física",
            "Proporção - Teste Z",
            f"p {res_prop_uni['sinal_h1']} {res_prop_uni['p0']*100:.1f}%",
            res_prop_uni
        )
        resumo_pa = formatar_resumo_atributo(
            "Pressão Alta",
            "Proporção - Teste Z",
            f"p {res_prop_bi['sinal_h1']} {res_prop_bi['p0']*100:.1f}%",
            res_prop_bi
        )
        resumo_peso = formatar_resumo_atributo(
            "Peso Corporal",
            "Média - Teste t",
            f"μ {res_med_uni['sinal_h1']} {res_med_uni['mu0']:.1f} kg",
            res_med_uni
        )
        resumo_alt = formatar_resumo_atributo(
            "Altura",
            "Média - Teste t",
            f"μ {res_med_bi['sinal_h1']} {res_med_bi['mu0']:.1f} cm",
            res_med_bi
        )

        st.subheader("Resumo dos Resultados")
        st.markdown(
            f"- **Amostragem Aleatória Simples:** A amostra possui **{total_amo} entrevistas** ({perc_amostra:.2f}% da população de {total_pop} registros). "
            f"{frase_ic}\n"
            f"{resumo_af}\n"
            f"{resumo_pa}\n"
            f"{resumo_peso}\n"
            f"{resumo_alt}"
        )

        st.divider()

        fig_comp, (ax_p, ax_m) = plt.subplots(1, 2, figsize=(11, 4.2))

        vars_p = ['Atividade Física', 'Pressão Alta']
        pop_p = [(df_pop['AtividadeFisica'] == 1).mean() * 100, (df_pop['PressaoAlta'] == 1).mean() * 100]
        amo_p = [(df_amostra['AtividadeFisica'] == 1).mean() * 100, (df_amostra['PressaoAlta'] == 1).mean() * 100]
        x = np.arange(len(vars_p))
        largura = 0.35
        ax_p.bar(x - largura/2, pop_p, largura, label=f'População (N={total_pop})', color='#1f77b4')
        ax_p.bar(x + largura/2, amo_p, largura, label=f'Amostra (n={total_amo})', color='#ff7f0e')
        ax_p.set_xticks(x)
        ax_p.set_xticklabels(vars_p)
        ax_p.set_ylabel('Proporção (%)')
        ax_p.set_title('Comparação de Proporções (%)')
        ax_p.set_ylim(0, 80)
        ax_p.legend()
        ax_p.grid(axis='y', linestyle=':', alpha=0.6)

        vars_m = ['Peso (kg)', 'Altura (cm)']
        pop_m = [df_pop['PesoKg'].mean(), df_pop['AlturaCm'].mean()]
        amo_m = [df_amostra['PesoKg'].mean(), df_amostra['AlturaCm'].mean()]
        x2 = np.arange(len(vars_m))
        ax_m.bar(x2 - largura/2, pop_m, largura, label=f'População (N={total_pop})', color='#2ca02c')
        ax_m.bar(x2 + largura/2, amo_m, largura, label=f'Amostra (n={total_amo})', color='#d62728')
        ax_m.set_xticks(x2)
        ax_m.set_xticklabels(vars_m)
        ax_m.set_ylabel('Valor Médio')
        ax_m.set_title('Comparação de Médias')
        ax_m.set_ylim(0, 200)
        ax_m.legend()
        ax_m.grid(axis='y', linestyle=':', alpha=0.6)

        st.pyplot(fig_comp)
        plt.close(fig_comp)
