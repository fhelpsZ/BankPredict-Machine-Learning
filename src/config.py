"""Configurações centralizadas do BankPredict.

Tudo que precisa ser igual em todas as etapas (caminhos, semente, proporção de
teste, nomes de colunas) fica aqui. Assim, se algo mudar, muda em UM lugar só.
"""
from pathlib import Path

# --- Caminhos (relativos à raiz do projeto, nunca absolutos da máquina) -------
RAIZ = Path(__file__).resolve().parents[1]
DADOS_BRUTOS = RAIZ / "data" / "raw" / "bank-additional-full.csv"
DIR_PROCESSADOS = RAIZ / "data" / "processed"
DIR_MODELOS = RAIZ / "models"
DIR_RELATORIOS = RAIZ / "reports"
DIR_FIGURAS = DIR_RELATORIOS / "figuras"
DIR_LOGS = RAIZ / "logs"

ARQ_INDICES_SPLIT = DIR_PROCESSADOS / "indices_treino_teste.json"
ARQ_PROBAS_TESTE = DIR_PROCESSADOS / "probabilidades_teste.csv"
ARQ_RESULTADOS = DIR_RELATORIOS / "resultados_experimentos.csv"
ARQ_DIAGNOSTICO = DIR_RELATORIOS / "diagnostico_dados.json"
ARQ_METRICAS_FINAL = DIR_RELATORIOS / "metricas_modelo_final.json"
ARQ_MODELO = DIR_MODELOS / "modelo_final.joblib"
ARQ_METADADOS_MODELO = DIR_MODELOS / "modelo_final_metadata.json"
ARQ_LOG_PREDICOES = DIR_LOGS / "predicoes.csv"

# --- Reprodutibilidade --------------------------------------------------------
SEMENTE = 42
TAMANHO_TESTE = 0.20
N_FOLDS_CV = 5            # validação cruzada SOMENTE dentro do treino
LIMIAR_DECISAO = 0.5      # limiar usado por .predict() nos classificadores
FUSO_HORARIO = "America/Fortaleza"

# --- Colunas ------------------------------------------------------------------
SEPARADOR_CSV = ";"
COLUNA_ALVO = "y"
# duration só é conhecida DEPOIS da ligação -> vazamento de dados (ver relatório)
COLUNAS_VAZAMENTO = ["duration"]
VALOR_PDAYS_SEM_CONTATO = 999
