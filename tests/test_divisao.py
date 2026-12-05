import numpy as np

from src import config
from src.divisao_dados import dividir_treino_teste
from src.preprocessamento import construir_pipeline
from src.utils import hash_indices, ler_json
from sklearn.linear_model import LogisticRegression


def test_tamanhos_80_20(df_completo):
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(df_completo)
    assert len(X_tr) + len(X_te) == len(df_completo)
    assert len(X_te) == round(len(df_completo) * 0.20)


def test_divisao_estratificada(df_completo):
    _, _, y_tr, y_te = dividir_treino_teste(df_completo)
    assert abs(y_tr.mean() - y_te.mean()) < 0.001
    assert abs(y_tr.mean() - 0.1127) < 0.001


def test_divisao_reprodutivel_e_sem_sobreposicao(df_completo):
    a = dividir_treino_teste(df_completo)
    b = dividir_treino_teste(df_completo)
    assert hash_indices(a[1].index) == hash_indices(b[1].index)
    assert not (set(a[0].index) & set(a[1].index))


def test_indices_salvos_batem_com_a_divisao(df_completo):
    X_tr, X_te, _, _ = dividir_treino_teste(df_completo)
    salvo = ler_json(config.ARQ_INDICES_SPLIT)
    assert salvo["indices_teste"] == sorted(int(i) for i in X_te.index)
    assert salvo["hash_indices_teste"] == hash_indices(X_te.index)
    assert salvo["interseccao_treino_teste"] == 0


def test_sem_vazamento_o_escalonador_aprende_so_do_treino(df_completo):
    """O StandardScaler deve ter a média do TREINO, não a da base inteira."""
    X_tr, X_te, y_tr, _ = dividir_treino_teste(df_completo)
    pipe = construir_pipeline(LogisticRegression(max_iter=300), X_tr).fit(X_tr, y_tr)
    escal = pipe.named_steps["preprocessamento"].named_transformers_["numerico"].named_steps["escalonador"]
    idx_age = pipe.named_steps["preprocessamento"].transformers_[0][2].index("age")
    assert np.isclose(escal.mean_[idx_age], X_tr["age"].mean())
    assert not np.isclose(escal.mean_[idx_age], df_completo["age"].mean(), atol=1e-12)
