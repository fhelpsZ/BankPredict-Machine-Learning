"""Verificação INDEPENDENTE das métricas: fórmulas à mão + recálculo a partir das probabilidades salvas."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.avaliacao import calcular_metricas, metricas_sempre_no
from src.divisao_dados import dividir_treino_teste
from src.predicao import carregar_modelo

pytestmark = pytest.mark.skipif(not config.ARQ_RESULTADOS.exists() or not config.ARQ_MODELO.exists(),
                                reason="Rode antes: experimentos e treinamento_final")


def test_metricas_contra_calculo_manual():
    y = [1, 1, 0, 0, 0, 0]
    p = [0.9, 0.4, 0.6, 0.1, 0.2, 0.3]          # limiar 0,5 -> prevê [1,0,1,0,0,0]
    m = calcular_metricas(y, p)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 3)
    assert m["precision"] == pytest.approx(1 / 2) and m["recall"] == pytest.approx(1 / 2)
    assert m["f1"] == pytest.approx(0.5) and m["accuracy"] == pytest.approx(4 / 6)
    assert m["roc_auc"] == pytest.approx(0.875)  # 7 de 8 pares (positivo,negativo) bem ordenados


def test_referencia_sempre_no(df_completo):
    _, _, _, y_te = dividir_treino_teste(df_completo)
    m = metricas_sempre_no(y_te)
    assert m["recall"] == 0 and m["tp"] == 0
    assert m["accuracy"] == pytest.approx(1 - y_te.mean())


def test_csv_oficial_bate_com_recalculo_a_partir_das_probabilidades(df_completo):
    res = pd.read_csv(config.ARQ_RESULTADOS)
    probas = pd.read_csv(config.ARQ_PROBAS_TESTE, index_col=0)
    _, X_te, _, y_te = dividir_treino_teste(df_completo)
    assert list(probas.index) == list(X_te.index)               # mesmas linhas de teste, na mesma ordem
    assert (probas["y_true"].values == y_te.values).all()
    for _, r in res.iterrows():
        m = calcular_metricas(y_te, probas[f"exp{int(r.experimento)}"])
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            assert m[k] == pytest.approx(r[k], abs=1e-9), f"Exp {int(r.experimento)} {k}"
        assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (r.tn, r.fp, r.fn, r.tp)
        assert r.tn + r.fp + r.fn + r.tp == len(y_te)


def test_modelo_salvo_reproduz_as_probabilidades_do_experimento(df_completo):
    """O artefato .joblib precisa ser o mesmo modelo que gerou a linha do CSV."""
    pipe, meta = carregar_modelo()
    _, X_te, _, _ = dividir_treino_teste(df_completo)
    esperado = pd.read_csv(config.ARQ_PROBAS_TESTE, index_col=0)[f"exp{meta['experimento_id']}"]
    obtido = pipe.predict_proba(X_te[meta["colunas_entrada"]])[:, 1]
    assert np.allclose(obtido, esperado.values, atol=1e-9)
