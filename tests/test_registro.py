import csv
import json
from datetime import datetime

import pytest

from src.registro import COLUNAS_LOG, RegistroPredicaoErro, registrar_predicao


def _ler(caminho):
    with open(caminho, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_cria_pasta_arquivo_e_cabecalho(tmp_path, registro_valido):
    log = tmp_path / "pasta_nova" / "predicoes.csv"          # pasta ainda não existe
    registrar_predicao(registro_valido, "no", 0.0731, 6, "exp6-abc", caminho=log)
    linhas = _ler(log)
    assert list(linhas[0].keys()) == COLUNAS_LOG
    assert len(linhas) == 1


def test_acrescenta_sem_apagar_registros_anteriores(tmp_path, registro_valido):
    log = tmp_path / "predicoes.csv"
    registrar_predicao(registro_valido, "no", 0.10, 6, "v1", caminho=log)
    registrar_predicao({**registro_valido, "age": 55}, "yes", 0.80, 6, "v1", caminho=log)
    linhas = _ler(log)
    assert len(linhas) == 2
    assert json.loads(linhas[0]["dados_entrada_json"])["age"] == 40
    assert json.loads(linhas[1]["dados_entrada_json"])["age"] == 55
    assert [l["classe_prevista"] for l in linhas] == ["no", "yes"]


def test_conteudo_registrado(tmp_path, registro_valido):
    log = tmp_path / "p.csv"
    registrar_predicao(registro_valido, "yes", 0.5123456789, 3, "exp3-xyz", caminho=log)
    linha = _ler(log)[0]
    assert linha["experimento_id"] == "3" and linha["versao_modelo"] == "exp3-xyz"
    assert float(linha["probabilidade_yes"]) == pytest.approx(0.512346, abs=1e-6)
    assert json.loads(linha["dados_entrada_json"]) == registro_valido


def test_fuso_horario_america_fortaleza(tmp_path, registro_valido):
    log = tmp_path / "p.csv"
    registrar_predicao(registro_valido, "no", 0.1, 1, "v", caminho=log)
    ts = datetime.fromisoformat(_ler(log)[0]["data_hora"])
    assert ts.utcoffset().total_seconds() == -3 * 3600       # Fortaleza = UTC-3 o ano todo


def test_falha_de_gravacao_nao_e_silenciada(tmp_path, registro_valido):
    diretorio = tmp_path / "isto_e_um_diretorio"
    diretorio.mkdir()
    with pytest.raises(RegistroPredicaoErro):
        registrar_predicao(registro_valido, "no", 0.1, 1, "v", caminho=diretorio)


def test_cabecalho_inesperado_gera_erro(tmp_path, registro_valido):
    log = tmp_path / "p.csv"
    log.write_text("coluna_errada\n1\n", encoding="utf-8")
    with pytest.raises(RegistroPredicaoErro):
        registrar_predicao(registro_valido, "no", 0.1, 1, "v", caminho=log)


def test_gravacoes_simultaneas_nao_corrompem_o_csv(tmp_path, registro_valido):
    """20 threads gravando ao mesmo tempo: 20 linhas, 1 só cabeçalho, nenhuma linha quebrada."""
    import threading
    log = tmp_path / "concorrente.csv"
    def gravar(i):
        registrar_predicao({**registro_valido, "age": 20 + i}, "no", 0.1, 6, "v", caminho=log)
    threads = [threading.Thread(target=gravar, args=(i,)) for i in range(20)]
    [t.start() for t in threads]; [t.join() for t in threads]
    linhas = _ler(log)
    assert len(linhas) == 20
    assert sorted(json.loads(l["dados_entrada_json"])["age"] for l in linhas) == list(range(20, 40))
    assert log.read_text(encoding="utf-8").count("data_hora,experimento_id") == 1
