import pytest

from src.divisao_dados import dividir_treino_teste
from src.experimentos import (EXPERIMENTOS, treinar_experimento, oversampling_aleatorio,
                              preparar_dados_experimento, subamostra_estratificada)
from src.utils import hash_indices


def test_requisitos_do_professor_na_matriz_de_experimentos():
    assert len(EXPERIMENTOS) >= 6
    assert len({e.algoritmo for e in EXPERIMENTOS}) >= 3
    assert sum(e.tipo_alteracao == "dados" for e in EXPERIMENTOS) >= 2


def test_conjunto_de_teste_identico_em_todos_os_experimentos(df_completo):
    X_tr, X_te, y_tr, _ = dividir_treino_teste(df_completo)
    hash_ref = hash_indices(X_te.index)
    for exp in EXPERIMENTOS:
        X_tr_e, y_tr_e, X_te_e = preparar_dados_experimento(exp, X_tr, y_tr, X_te)
        assert hash_indices(X_te_e.index) == hash_ref, f"Exp {exp.numero} alterou o teste"
        assert set(X_tr_e.index) <= set(X_tr.index)                 # nada de teste no treino
        assert not (set(X_tr_e.index) & set(X_te_e.index))


def test_experimento_4_remove_nr_employed_do_treino_e_do_teste(df_completo):
    X_tr, X_te, y_tr, _ = dividir_treino_teste(df_completo)
    exp = next(e for e in EXPERIMENTOS if e.numero == 4)
    a, _, b = preparar_dados_experimento(exp, X_tr, y_tr, X_te)
    assert "nr.employed" not in a.columns and "nr.employed" not in b.columns
    assert "nr.employed" in X_te.columns                              # original intacto


def test_experimento_5_usa_metade_estratificada_do_treino(df_completo):
    X_tr, _, y_tr, _ = dividir_treino_teste(df_completo)
    X_sub, y_sub = subamostra_estratificada(X_tr, y_tr)
    assert abs(len(X_sub) - len(X_tr) / 2) <= 1
    assert abs(y_sub.mean() - y_tr.mean()) < 0.002


def test_experimento_6_balanceia_so_o_treino(df_completo):
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(df_completo)
    X_bal, y_bal = oversampling_aleatorio(X_tr, y_tr)
    assert y_bal.value_counts().nunique() == 1                        # 50/50
    assert len(y_bal) == 2 * (y_tr == 0).sum()
    assert set(X_bal.index) <= set(X_tr.index)                        # só linhas do treino
    assert abs(y_te.mean() - 0.1127) < 0.001                          # teste continua desbalanceado


@pytest.mark.parametrize("numero", [1, 2, 3, 4, 5, 6])
def test_cada_experimento_treina_e_gera_probabilidades(df_amostra, numero):
    """Treina cada configuração numa amostra pequena (rápido) e confere a saída."""
    X_tr, X_te, y_tr, _ = dividir_treino_teste(df_amostra)
    exp = next(e for e in EXPERIMENTOS if e.numero == numero)
    assert exp.fabrica() is not None
    X_a, y_a, X_b = preparar_dados_experimento(exp, X_tr, y_tr, X_te)
    pipe, tempo, n = treinar_experimento(exp, X_a, y_a)
    p = pipe.predict_proba(X_b)[:, 1]
    assert len(p) == len(X_b) and ((p >= 0) & (p <= 1)).all()
    assert tempo >= 0 and n > 0
