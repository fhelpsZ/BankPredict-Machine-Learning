"""Carregamento do modelo salvo, validação das entradas e previsão.

Este módulo é a ÚNICA ponte entre o app e o modelo: o Streamlit nunca treina.
"""
import warnings
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.utils import ler_json


def verificar_compatibilidade(meta: dict) -> None:
    """Compara a versão do scikit-learn do modelo salvo com a instalada.

    Versão menor diferente (ex.: 1.9 vs 1.8) pode quebrar o arquivo .joblib:
    erro claro. Só o patch diferente: apenas aviso.
    """
    import sklearn
    salvo = meta.get("versoes_dependencias", {}).get("scikit-learn")
    atual = sklearn.__version__
    if not salvo or salvo == atual:
        return
    if salvo.split(".")[:2] != atual.split(".")[:2]:
        raise RuntimeError(
            f"O modelo foi salvo com scikit-learn {salvo}, mas o ambiente tem {atual}. "
            f"Instale a versão correta (pip install -r requirements.txt) ou gere o modelo de novo "
            f"(python -m src.treinamento_final).")
    warnings.warn(f"scikit-learn do modelo ({salvo}) difere do instalado ({atual}).", stacklevel=2)


def carregar_modelo(caminho_modelo: Path = config.ARQ_MODELO,
                    caminho_meta: Path = config.ARQ_METADADOS_MODELO):
    """Retorna (pipeline, metadados). Falha com mensagem clara se faltar o artefato."""
    if not Path(caminho_modelo).exists() or not Path(caminho_meta).exists():
        raise FileNotFoundError(
            "Modelo não encontrado. Gere-o com: python -m src.treinamento_final")
    meta = ler_json(caminho_meta)
    verificar_compatibilidade(meta)
    return joblib.load(caminho_modelo), meta


def validar_entrada(entrada: dict, campos: dict) -> None:
    """Valida tipos, faixas observadas no treino e consistência de pdays/previous/poutcome.

    Levanta ValueError listando TODOS os problemas encontrados.
    """
    erros = []
    faltando = [c for c in campos if c not in entrada]
    extras = [c for c in entrada if c not in campos]
    if faltando:
        erros.append(f"Campos ausentes: {faltando}")
    if extras:
        erros.append(f"Campos não utilizados pelo modelo: {extras}")
    for nome, spec in campos.items():
        if nome not in entrada:
            continue
        valor = entrada[nome]
        if spec["tipo"] == "categorico":
            if valor not in spec["opcoes"]:
                erros.append(f"{nome}: '{valor}' não é uma categoria conhecida {spec['opcoes']}")
        else:
            try:
                v = float(valor)
            except (TypeError, ValueError):
                erros.append(f"{nome}: valor numérico inválido ({valor!r})")
                continue
            # pdays aceita 999 (= nunca contatado) além da faixa de dias reais
            if nome == "pdays" and v == config.VALOR_PDAYS_SEM_CONTATO:
                continue
            if not (spec["min"] <= v <= spec["max"]):
                erros.append(f"{nome}: {v} fora da faixa observada [{spec['min']}, {spec['max']}]")
    # Regras de consistência confirmadas nos dados (ver relatório)
    if not erros and "pdays" in entrada:
        contatado = float(entrada["pdays"]) != config.VALOR_PDAYS_SEM_CONTATO
        if not contatado and (entrada.get("previous", 0) != 0 or entrada.get("poutcome") != "nonexistent"):
            erros.append("Cliente nunca contatado (pdays=999) deve ter previous=0 e poutcome='nonexistent'.")
        if contatado and (entrada.get("previous", 0) < 1 or entrada.get("poutcome") == "nonexistent"):
            erros.append("Cliente já contatado deve ter previous>=1 e poutcome 'failure' ou 'success'.")
    if erros:
        raise ValueError("\n".join(erros))


def prever(pipeline, entrada: dict, ordem_colunas: list):
    """Executa o Pipeline salvo em UM registro. Retorna (classe 'yes'/'no', prob. de 'yes')."""
    X = pd.DataFrame([entrada], columns=ordem_colunas)
    proba = float(pipeline.predict_proba(X)[0, 1])
    classe = "yes" if proba >= config.LIMIAR_DECISAO else "no"
    return classe, proba
