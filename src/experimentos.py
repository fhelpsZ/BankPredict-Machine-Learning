"""Seis experimentos de classificação, avaliados no MESMO conjunto de teste.

Regras seguidas (exigência do professor + boas práticas):
  * O teste é separado uma vez (src/divisao_dados.py) e NUNCA é usado para
    treinar, reamostrar ou escolher hiperparâmetros.
  * Hiperparâmetros FIXOS (sem busca), definidos a priori -> nada é ajustado
    olhando o teste.
  * Para a ESCOLHA do modelo usamos validação cruzada estratificada DENTRO do
    treino (colunas cv_*). O teste serve para reportar o desempenho final de
    todos os experimentos.
  * Experimentos 4, 5 e 6 modificam os DADOS (não só o algoritmo).
  * Oversampling (Exp. 6) é aplicado só nos dados de treino de cada fold e no
    treino final; validação e teste ficam intactos.

Uso:  python -m src.experimentos
"""
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils import resample

from src import config
from src.avaliacao import calcular_metricas, metricas_sempre_no
from src.divisao_dados import dividir_treino_teste, salvar_indices
from src.preprocessamento import construir_pipeline
from src.utils import carregar_base, hash_indices, salvar_json


# ----------------------------------------------------------------------------
# Fábricas de estimadores (hiperparâmetros fixos e documentados)
# ----------------------------------------------------------------------------
def criar_regressao_logistica():
    return LogisticRegression(max_iter=1000, random_state=config.SEMENTE)


def criar_random_forest():
    # min_samples_leaf=5 limita o tamanho das árvores (arquivo .joblib menor, menos RAM)
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                  random_state=config.SEMENTE, n_jobs=1)


def criar_gradient_boosting():
    return GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3,
                                      random_state=config.SEMENTE)


# ----------------------------------------------------------------------------
# Modificações nos DADOS (sempre aplicadas só ao treino)
# ----------------------------------------------------------------------------
def subamostra_estratificada(X, y, fracao=0.5):
    """Mantém `fracao` do treino, preservando a proporção das classes."""
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=fracao, stratify=y,
                                          random_state=config.SEMENTE)
    return X_sub, y_sub


def oversampling_aleatorio(X, y):
    """Duplica (com reposição) registros da classe minoritária até igualar a maioria.

    Equivale a imblearn.RandomOverSampler(random_state=42), sem dependência extra.
    """
    minoria = y == y.value_counts().idxmin()
    X_min, y_min = X[minoria], y[minoria]
    X_maj, y_maj = X[~minoria], y[~minoria]
    X_up, y_up = resample(X_min, y_min, replace=True, n_samples=len(y_maj),
                          random_state=config.SEMENTE)
    X_novo = pd.concat([X_maj, X_up])
    y_novo = pd.concat([y_maj, y_up])
    ordem = np.random.RandomState(config.SEMENTE).permutation(len(y_novo))
    return X_novo.iloc[ordem], y_novo.iloc[ordem]


@dataclass
class Experimento:
    numero: int
    algoritmo: str
    alteracao: str
    tipo_alteracao: str                  # "algoritmo" ou "dados"
    fabrica: Callable
    colunas_removidas: list = field(default_factory=list)
    transformacao_base: Callable = None  # aplicada UMA vez ao treino completo
    transformacao_fold: Callable = None  # aplicada ao treino de cada fold / treino final


EXPERIMENTOS = [
    Experimento(1, "Regressão Logística", "Nenhuma (baseline, 100% do treino)", "algoritmo",
                criar_regressao_logistica),
    Experimento(2, "Random Forest", "Troca do algoritmo (mesmos dados do Exp. 1)", "algoritmo",
                criar_random_forest),
    Experimento(3, "Gradient Boosting", "Troca do algoritmo (mesmos dados do Exp. 1)", "algoritmo",
                criar_gradient_boosting),
    Experimento(4, "Regressão Logística", "DADOS: remoção da variável nr.employed", "dados",
                criar_regressao_logistica, colunas_removidas=["nr.employed"]),
    Experimento(5, "Regressão Logística", "DADOS: apenas 50% do treino (amostra estratificada)", "dados",
                criar_regressao_logistica, transformacao_base=subamostra_estratificada),
    Experimento(6, "Regressão Logística", "DADOS: oversampling aleatório da classe 'yes' (só no treino)", "dados",
                criar_regressao_logistica, transformacao_fold=oversampling_aleatorio),
]


def treinar_experimento(exp: Experimento, X, y):
    """Aplica a transformação de fold (se houver) e treina o Pipeline completo."""
    if exp.transformacao_fold is not None:
        X, y = exp.transformacao_fold(X, y)
    pipe = construir_pipeline(exp.fabrica(), X)
    t0 = time.perf_counter()
    pipe.fit(X, y)
    return pipe, time.perf_counter() - t0, len(y)


def validacao_cruzada(exp: Experimento, X, y) -> dict:
    """CV estratificada só no treino (para ESCOLHER o modelo sem olhar o teste)."""
    skf = StratifiedKFold(n_splits=config.N_FOLDS_CV, shuffle=True, random_state=config.SEMENTE)
    linhas = []
    for tr, va in skf.split(X, y):
        pipe, _, _ = treinar_experimento(exp, X.iloc[tr], y.iloc[tr])
        m = calcular_metricas(y.iloc[va], pipe.predict_proba(X.iloc[va])[:, 1])
        linhas.append(m)
    cv = pd.DataFrame(linhas)
    return {f"cv_{k}_media": float(cv[k].mean()) for k in ["pr_auc", "roc_auc", "f1", "recall", "precision"]} | {
        "cv_pr_auc_dp": float(cv["pr_auc"].std()), "cv_f1_dp": float(cv["f1"].std())}


def preparar_dados_experimento(exp: Experimento, X_treino, y_treino, X_teste):
    """Aplica as modificações de dados do experimento (treino) e o mesmo corte de colunas ao teste."""
    X_tr, y_tr, X_te = X_treino, y_treino, X_teste
    if exp.colunas_removidas:
        X_tr = X_tr.drop(columns=exp.colunas_removidas)
        X_te = X_te.drop(columns=exp.colunas_removidas)
    if exp.transformacao_base is not None:
        X_tr, y_tr = exp.transformacao_base(X_tr, y_tr)
    return X_tr, y_tr, X_te


def _observacao(num: int, m: dict, base: dict) -> str:
    d = lambda k: m[k] - base[k]
    comp = (f"vs Exp.1: ΔF1={d('f1'):+.3f}, ΔRecall={d('recall'):+.3f}, "
            f"ΔPR-AUC={d('pr_auc'):+.3f}, ΔPrecision={d('precision'):+.3f}")
    return f"Baseline de referência. Recall={m['recall']:.3f}; F1={m['f1']:.3f}" if num == 1 else comp


def executar(com_cv: bool = True) -> pd.DataFrame:
    df = carregar_base()
    X_treino, X_teste, y_treino, y_teste = dividir_treino_teste(df)
    info = salvar_indices(X_treino, X_teste, y_treino, y_teste)
    hash_teste_ref = info["hash_indices_teste"]
    indices_treino = set(X_treino.index)

    print(f"Treino={len(X_treino)}  Teste={len(X_teste)}  hash_teste={hash_teste_ref[:12]}...")
    resultados, probas = [], pd.DataFrame({"y_true": y_teste})

    for exp in EXPERIMENTOS:
        print(f"\n>>> Experimento {exp.numero}: {exp.algoritmo} | {exp.alteracao}")
        X_tr, y_tr, X_te = preparar_dados_experimento(exp, X_treino, y_treino, X_teste)

        # --- garantias metodológicas (falham ruidosamente se violadas) ---
        assert hash_indices(X_te.index) == hash_teste_ref, "O conjunto de teste mudou!"
        assert set(X_tr.index) <= indices_treino, "Registro de teste vazou para o treino!"
        assert not (set(X_tr.index) & set(X_te.index)), "Treino e teste se sobrepõem!"

        cv = validacao_cruzada(exp, X_tr, y_tr) if com_cv else {}
        pipe, tempo, n_usado = treinar_experimento(exp, X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        probas[f"exp{exp.numero}"] = proba
        m = calcular_metricas(y_teste, proba)

        params = {k: v for k, v in exp.fabrica().get_params().items()
                  if k in ("C", "max_iter", "n_estimators", "min_samples_leaf", "learning_rate",
                           "max_depth", "random_state", "n_jobs", "solver")}
        resultados.append({
            "experimento": exp.numero, "algoritmo": exp.algoritmo, "alteracao": exp.alteracao,
            "tipo_alteracao": exp.tipo_alteracao,
            "n_treino_usado": n_usado, "n_teste": len(X_te), "n_atributos_entrada": X_tr.shape[1],
            **m, "tempo_treino_s": round(tempo, 2), **cv,
            "hiperparametros": str(params), "random_state": config.SEMENTE,
            "hash_teste": hash_indices(X_te.index),
        })
        print(f"    F1={m['f1']:.3f} Recall={m['recall']:.3f} Prec={m['precision']:.3f} "
              f"PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f} | treino {tempo:.1f}s")

    res = pd.DataFrame(resultados)
    base = res.iloc[0].to_dict()
    res["observacao"] = [_observacao(int(r["experimento"]), r, base) for r in res.to_dict("records")]
    config.DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    res.to_csv(config.ARQ_RESULTADOS, index=False)
    config.DIR_PROCESSADOS.mkdir(parents=True, exist_ok=True)
    probas.to_csv(config.ARQ_PROBAS_TESTE)
    salvar_json({"descricao": "Classificador que sempre prevê 'no' no conjunto de teste",
                 **metricas_sempre_no(y_teste)}, config.DIR_RELATORIOS / "referencia_sempre_no.json")
    print(f"\nResultados salvos em {config.ARQ_RESULTADOS.relative_to(config.RAIZ)}")
    return res


if __name__ == "__main__":
    executar()
