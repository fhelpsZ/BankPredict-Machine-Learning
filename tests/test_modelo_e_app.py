"""Testes do artefato salvo (models/) e do app Streamlit (sem navegador, via AppTest)."""
import csv
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.predicao import carregar_modelo, prever, validar_entrada
from src.utils import ler_json

pytestmark = pytest.mark.skipif(not config.ARQ_MODELO.exists(),
                                reason="Gere o modelo antes: python -m src.treinamento_final")


@pytest.fixture(scope="module")
def modelo():
    return carregar_modelo()


def test_modelo_nao_usa_duration(modelo):
    pipe, meta = modelo
    assert "duration" not in meta["colunas_entrada"]
    assert "duration" in meta["colunas_excluidas_vazamento"]
    assert not any("duration" in str(c) for c in pipe.named_steps["preprocessamento"].get_feature_names_out())


def test_salvar_e_carregar_modelo_preserva_previsoes(modelo, tmp_path, registro_valido):
    pipe, meta = modelo
    X = pd.DataFrame([registro_valido], columns=meta["colunas_entrada"])
    antes = pipe.predict_proba(X)
    destino = tmp_path / "copia.joblib"
    joblib.dump(pipe, destino)
    depois = joblib.load(destino).predict_proba(X)
    assert np.allclose(antes, depois)


def test_modelo_prediz_registro_novo_e_categoria_desconhecida(modelo, registro_valido):
    pipe, meta = modelo
    cls, p = prever(pipe, registro_valido, meta["colunas_entrada"])
    assert cls in ("yes", "no") and 0 <= p <= 1
    cls2, p2 = prever(pipe, {**registro_valido, "job": "categoria-nova"}, meta["colunas_entrada"])
    assert 0 <= p2 <= 1


def test_metadados_completos(modelo):
    _, meta = modelo
    for chave in ["experimento_id", "versao_modelo", "versoes_dependencias", "semente", "metricas_teste",
                  "campos", "hash_indices_teste", "sha256_arquivo"]:
        assert chave in meta
    assert meta["versoes_dependencias"]["scikit-learn"]
    assert ler_json(config.ARQ_METRICAS_FINAL)["experimento_id"] == meta["experimento_id"]


def test_validacao_de_entradas(modelo, registro_valido):
    _, meta = modelo
    campos = meta["campos"]
    validar_entrada(registro_valido, campos)                                        # válido
    with pytest.raises(ValueError, match="categoria"):
        validar_entrada({**registro_valido, "job": "astronauta"}, campos)
    with pytest.raises(ValueError, match="faixa"):
        validar_entrada({**registro_valido, "age": 500}, campos)
    with pytest.raises(ValueError, match="nunca contatado"):
        validar_entrada({**registro_valido, "previous": 3}, campos)                 # 999 + previous>0
    with pytest.raises(ValueError, match="ausentes"):
        validar_entrada({k: v for k, v in registro_valido.items() if k != "age"}, campos)


def test_app_prediz_e_registra_no_log(modelo, tmp_path, monkeypatch):
    """Executa o app de verdade (AppTest), clica em 'Prever' e confere o log gravado."""
    from streamlit.testing.v1 import AppTest
    log = tmp_path / "logs" / "predicoes.csv"
    monkeypatch.setattr(config, "ARQ_LOG_PREDICOES", log)
    at = AppTest.from_file(str(config.RAIZ / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert not any("duration" in str(w.label).lower() for w in at.number_input)    # sem duration na tela
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("registrada" in str(i.value) for i in at.info)
    with open(log, encoding="utf-8", newline="") as f:
        linhas = list(csv.DictReader(f))
    assert len(linhas) == 1 and linhas[0]["classe_prevista"] in ("yes", "no")
    assert "duration" not in json.loads(linhas[0]["dados_entrada_json"])
    # segunda previsão é ACRESCENTADA, não sobrescreve
    at.button[0].click().run()
    with open(log, encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 2


def test_app_fluxo_cliente_ja_contatado(modelo, tmp_path, monkeypatch):
    """Marcar 'já contatado' deve exibir os campos extras e gravar pdays/previous/poutcome coerentes."""
    from streamlit.testing.v1 import AppTest
    log = tmp_path / "predicoes.csv"
    monkeypatch.setattr(config, "ARQ_LOG_PREDICOES", log)
    at = AppTest.from_file(str(config.RAIZ / "app.py"), default_timeout=60).run()
    at.checkbox(key="ja_contatado").set_value(True).run()          # fora do form -> reexecuta já
    assert any(w.label == "Dias desde o último contato" for w in at.number_input)
    at.number_input(key="dias_ultimo_contato").set_value(6)
    at.number_input(key="previous").set_value(2)
    at.selectbox(key="poutcome").set_value("success")
    at.button[0].click().run()
    assert not at.exception, at.exception
    with open(log, encoding="utf-8", newline="") as f:
        entrada = json.loads(list(csv.DictReader(f))[0]["dados_entrada_json"])
    assert (entrada["pdays"], entrada["previous"], entrada["poutcome"]) == (6, 2, "success")


def test_app_defaults_sao_as_categorias_mais_frequentes(modelo):
    from streamlit.testing.v1 import AppTest
    _, meta = modelo
    at = AppTest.from_file(str(config.RAIZ / "app.py"), default_timeout=60).run()
    for nome in ("job", "month", "contact", "education"):
        assert at.selectbox(key=nome).value == meta["campos"][nome]["moda"]
