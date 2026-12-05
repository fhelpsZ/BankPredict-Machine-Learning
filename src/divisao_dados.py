"""Divisão FIXA treino/teste (80/20, estratificada, semente 42).

O teste é separado UMA vez, antes de qualquer experimento, e nunca mais é
tocado para treinar. Os índices ficam salvos em data/processed para provar que
o conjunto de teste é idêntico em todos os experimentos.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.preprocessamento import separar_x_y
from src.utils import carregar_base, hash_indices, salvar_json


def dividir_treino_teste(df: pd.DataFrame):
    """Retorna X_treino, X_teste, y_treino, y_teste (já sem `duration`)."""
    X, y = separar_x_y(df)
    return train_test_split(
        X, y,
        test_size=config.TAMANHO_TESTE,
        random_state=config.SEMENTE,
        stratify=y,
    )


def salvar_indices(X_treino, X_teste, y_treino, y_teste) -> dict:
    info = {
        "semente": config.SEMENTE,
        "tamanho_teste": config.TAMANHO_TESTE,
        "n_treino": int(len(X_treino)),
        "n_teste": int(len(X_teste)),
        "yes_treino": int(y_treino.sum()),
        "yes_teste": int(y_teste.sum()),
        "pct_yes_treino": round(float(y_treino.mean() * 100), 3),
        "pct_yes_teste": round(float(y_teste.mean() * 100), 3),
        "hash_indices_treino": hash_indices(X_treino.index),
        "hash_indices_teste": hash_indices(X_teste.index),
        "interseccao_treino_teste": int(len(set(X_treino.index) & set(X_teste.index))),
        "indices_treino": sorted(int(i) for i in X_treino.index),
        "indices_teste": sorted(int(i) for i in X_teste.index),
    }
    salvar_json(info, config.ARQ_INDICES_SPLIT)
    return info


if __name__ == "__main__":
    df = carregar_base()
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(df)
    info = salvar_indices(X_tr, X_te, y_tr, y_te)
    print(f"Treino: {info['n_treino']} registros ({info['pct_yes_treino']}% yes)")
    print(f"Teste : {info['n_teste']} registros ({info['pct_yes_teste']}% yes)")
    print(f"Interseção treino∩teste: {info['interseccao_treino_teste']} (deve ser 0)")
    print(f"Hash do teste: {info['hash_indices_teste'][:16]}...")
    print(f"Índices salvos em {config.ARQ_INDICES_SPLIT.relative_to(config.RAIZ)}")
