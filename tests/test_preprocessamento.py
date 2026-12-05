import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import config
from src.preprocessamento import (adicionar_atributos, construir_pipeline, identificar_colunas,
                                  separar_x_y)


def test_duration_removida_dos_atributos(df_amostra):
    X, y = separar_x_y(df_amostra)
    assert "duration" not in X.columns
    assert config.COLUNA_ALVO not in X.columns
    assert X.shape[1] == 19
    assert set(y.unique()) <= {0, 1}


def test_pdays_999_vira_flag_e_zero(registro_valido):
    X = pd.DataFrame([registro_valido, {**registro_valido, "pdays": 5, "previous": 1, "poutcome": "failure"}])
    saida = adicionar_atributos(X)
    assert saida["previously_contacted"].tolist() == [0, 1]
    assert saida["pdays"].tolist() == [0, 5]          # 999 nunca chega ao modelo como "999 dias"
    assert X["pdays"].tolist() == [999, 5]            # a função não altera a entrada original


def test_pipeline_aceita_categoria_desconhecida(df_amostra, registro_valido):
    X, y = separar_x_y(df_amostra)
    pipe = construir_pipeline(LogisticRegression(max_iter=500), X).fit(X, y)
    novo = pd.DataFrame([{**registro_valido, "job": "profissao-inexistente"}])
    proba = pipe.predict_proba(novo)[0, 1]
    assert 0.0 <= proba <= 1.0                        # handle_unknown="ignore": sem erro


def test_pipeline_recebe_registro_cru_e_preve(df_amostra, registro_valido):
    X, y = separar_x_y(df_amostra)
    pipe = construir_pipeline(LogisticRegression(max_iter=500), X).fit(X, y)
    proba = pipe.predict_proba(pd.DataFrame([registro_valido], columns=X.columns))
    assert proba.shape == (1, 2) and abs(proba.sum() - 1) < 1e-9


def test_identificacao_de_colunas(df_amostra):
    X, _ = separar_x_y(df_amostra)
    num, cat = identificar_colunas(X)
    assert "previously_contacted" in num and "pdays" in num
    assert len(cat) == 10 and "job" in cat
