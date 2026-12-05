"""Seleção do experimento vencedor e treino do modelo final (Pipeline + joblib).

CRITÉRIO DE SELEÇÃO (usa SOMENTE a validação cruzada do TREINO; o teste não
participa da escolha):

  * padrão  "f1_cv"     -> maior F1 médio da CV (classe 'yes', limiar 0,5).
                           Desempate (diferença <= 0,005): maior PR-AUC médio da CV.
  * opcional "pr_auc_cv" -> maior PR-AUC médio da CV; desempate (<= 0,005) pelo F1.

TRANSPARÊNCIA: a primeira versão deste projeto usava "pr_auc_cv" como critério
principal. Ao ver a CV, notamos que os PR-AUC de todos os modelos são
praticamente iguais (diferenças ~1 desvio-padrão) e que o critério escolheria
Gradient Boosting por 0,001 de F1, um modelo que, no limiar 0,5 usado pelo app,
encontra só ~24% dos clientes 'yes'. Como o app devolve uma CLASSE, passamos a
avaliar o ponto de operação (F1 no limiar 0,5). A mudança foi feita depois de
ver a CV (nunca o teste) e está registrada no relatório; os dois critérios
podem ser comparados com:  python -m src.treinamento_final --criterio pr_auc_cv

Uso:  python -m src.treinamento_final [--criterio f1_cv|pr_auc_cv]
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from src import config
from src.avaliacao import calcular_metricas
from src.divisao_dados import dividir_treino_teste
from src.experimentos import EXPERIMENTOS, treinar_experimento, preparar_dados_experimento
from src.utils import (carregar_base, hash_arquivo, hash_indices, salvar_json,
                       versoes_dependencias)

TOLERANCIA_EMPATE = 0.005


def escolher_experimento(res: pd.DataFrame, criterio: str = "f1_cv") -> int:
    """Escolhe o experimento só com métricas de validação cruzada do treino."""
    if criterio == "f1_cv":
        principal, desempate = "cv_f1_media", "cv_pr_auc_media"
    elif criterio == "pr_auc_cv":
        principal, desempate = "cv_pr_auc_media", "cv_f1_media"
    else:
        raise ValueError(f"Critério desconhecido: {criterio}")
    melhor = res[principal].max()
    finalistas = res[res[principal] >= melhor - TOLERANCIA_EMPATE]
    return int(finalistas.sort_values(desempate, ascending=False).iloc[0]["experimento"])


def descrever_campos(X: pd.DataFrame) -> dict:
    """Campos (e domínios REAIS observados no treino) que o app deve oferecer."""
    campos = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            real = X[c][X[c] != config.VALOR_PDAYS_SEM_CONTATO] if c == "pdays" else X[c]
            campos[c] = {"tipo": "numerico", "min": float(real.min()), "max": float(real.max()),
                         "mediana": float(real.median()),
                         "inteiro": bool((X[c] % 1 == 0).all())}
        else:
            campos[c] = {"tipo": "categorico", "opcoes": sorted(X[c].unique().tolist()),
                         "moda": X[c].mode().iloc[0]}  # padrão do app = categoria mais frequente
    return campos


def main(criterio: str = "f1_cv") -> None:
    if not config.ARQ_RESULTADOS.exists():
        raise SystemExit("Rode antes: python -m src.experimentos")
    res = pd.read_csv(config.ARQ_RESULTADOS)
    numero = escolher_experimento(res, criterio)
    alternativas = {c: escolher_experimento(res, c) for c in ("f1_cv", "pr_auc_cv")}
    print(f"Escolhas por critério (só CV do treino): {alternativas}")
    exp = next(e for e in EXPERIMENTOS if e.numero == numero)
    print(f"Experimento escolhido: {numero} — {exp.algoritmo} | {exp.alteracao}")

    df = carregar_base()
    X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(df)
    X_tr, y_tr, X_te = preparar_dados_experimento(exp, X_treino, y_treino, X_teste)
    pipe, tempo, n_usado = treinar_experimento(exp, X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    metricas = calcular_metricas(y_teste, proba)

    config.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, config.ARQ_MODELO, compress=3)
    sha = hash_arquivo(config.ARQ_MODELO)
    versao = f"exp{numero}-{sha[:10]}"

    linha = res[res["experimento"] == numero].iloc[0]
    agora = datetime.now(ZoneInfo(config.FUSO_HORARIO)).isoformat(timespec="seconds")
    metadados = {
        "experimento_id": numero,
        "versao_modelo": versao,
        "algoritmo": exp.algoritmo,
        "alteracao": exp.alteracao,
        "hiperparametros": linha["hiperparametros"],
        "sha256_arquivo": sha,
        "treinado_em": agora,
        "semente": config.SEMENTE,
        "limiar_decisao": config.LIMIAR_DECISAO,
        "n_treino_usado": n_usado,
        "n_teste": int(len(X_te)),
        "hash_indices_teste": hash_indices(X_te.index),
        "colunas_entrada": X_tr.columns.tolist(),
        "colunas_excluidas_vazamento": config.COLUNAS_VAZAMENTO,
        "campos": descrever_campos(X_tr),
        "metricas_teste": metricas,
        "criterio_selecao": criterio,
        "escolha_por_criterio": alternativas,
        "cv_pr_auc_media": float(linha["cv_pr_auc_media"]),
        "cv_f1_media": float(linha["cv_f1_media"]),
        "versoes_dependencias": versoes_dependencias(),
        "tempo_treino_s": round(tempo, 2),
    }
    salvar_json(metadados, config.ARQ_METADADOS_MODELO)
    salvar_json({k: metadados[k] for k in metadados if k != "campos"}, config.ARQ_METRICAS_FINAL)
    print(f"Modelo salvo em {config.ARQ_MODELO.relative_to(config.RAIZ)} "
          f"({config.ARQ_MODELO.stat().st_size / 1e6:.2f} MB) | versão {versao}")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in metricas.items()})


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Treina e salva o modelo final.")
    ap.add_argument("--criterio", choices=["f1_cv", "pr_auc_cv"], default="f1_cv")
    main(ap.parse_args().criterio)
