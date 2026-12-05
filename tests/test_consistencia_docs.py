"""Garante que documentação, metadados e CSV oficial não divergem."""
import pandas as pd
import pytest

from src import config
from src.treinamento_final import escolher_experimento
from src.utils import hash_arquivo, hash_indices, ler_json

pytestmark = pytest.mark.skipif(not config.ARQ_RESULTADOS.exists() or not config.ARQ_MODELO.exists(),
                                reason="Rode antes: experimentos e treinamento_final")


def _br(v, casas=3):
    return f"{v:.{casas}f}".replace(".", ",")


def test_tabela_do_relatorio_bate_com_o_csv_oficial():
    res = pd.read_csv(config.ARQ_RESULTADOS)
    relatorio = (config.DIR_RELATORIOS / "relatorio_analise.md").read_text(encoding="utf-8")
    for _, x in res.iterrows():
        linha = next(l for l in relatorio.splitlines() if l.startswith(f"| {int(x.experimento)} |"))
        for valor in (_br(x.accuracy, 4), _br(x.precision), _br(x.recall), _br(x.f1), _br(x.roc_auc), _br(x.pr_auc)):
            assert valor in linha, f"Exp {int(x.experimento)}: {valor} não aparece no relatório"


def test_modelo_final_e_o_experimento_escolhido_e_bate_com_o_csv():
    res = pd.read_csv(config.ARQ_RESULTADOS)
    meta = ler_json(config.ARQ_METADADOS_MODELO)
    final = ler_json(config.ARQ_METRICAS_FINAL)
    assert meta["experimento_id"] == escolher_experimento(res, meta["criterio_selecao"])
    linha = res[res.experimento == meta["experimento_id"]].iloc[0]
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert meta["metricas_teste"][k] == pytest.approx(linha[k], abs=1e-9)
    assert final["metricas_teste"] == meta["metricas_teste"]


def test_hash_do_arquivo_do_modelo_e_versao_registrada():
    meta = ler_json(config.ARQ_METADADOS_MODELO)
    sha = hash_arquivo(config.ARQ_MODELO)
    assert meta["sha256_arquivo"] == sha
    assert meta["versao_modelo"] == f"exp{meta['experimento_id']}-{sha[:10]}"


def test_mesmo_teste_em_todos_os_experimentos_e_no_split_salvo():
    res = pd.read_csv(config.ARQ_RESULTADOS)
    split = ler_json(config.ARQ_INDICES_SPLIT)
    assert res["hash_teste"].nunique() == 1
    assert res["hash_teste"].iloc[0] == split["hash_indices_teste"] == hash_indices(split["indices_teste"])
    assert (res["n_teste"] == split["n_teste"]).all()


def test_requisitos_do_professor_no_csv_oficial():
    res = pd.read_csv(config.ARQ_RESULTADOS)
    assert len(res) >= 6
    assert res["algoritmo"].nunique() >= 3
    assert (res["tipo_alteracao"] == "dados").sum() >= 2


def test_cv_do_modelo_final_citada_no_relatorio_bate_com_o_csv():
    res = pd.read_csv(config.ARQ_RESULTADOS)
    x = res[res.experimento == 6].iloc[0]
    relatorio = (config.DIR_RELATORIOS / "relatorio_analise.md").read_text(encoding="utf-8")
    assert f"{_br(x.cv_f1_media)}±{_br(x.cv_f1_dp, 4)}" in relatorio
    assert x.cv_f1_media > res[res.experimento != 6].cv_f1_media.max()          # F1 da CV: Exp 6 é o maior
