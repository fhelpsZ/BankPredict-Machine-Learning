"""O diagnóstico precisa reproduzir os números reais da base (e o JSON salvo precisa bater)."""
from src import config
from src.diagnostico_dados import diagnosticar
from src.utils import ler_json


def test_diagnostico_reproduz_os_numeros_da_base(df_completo, capsys):
    d = diagnosticar(df_completo)
    assert (d["registros"], d["colunas"]) == (41188, 21)
    assert d["alvo"]["contagem"] == {"no": 36548, "yes": 4640}
    assert d["unknown"]["default"]["quantidade"] == 8597
    assert d["unknown"]["education"]["quantidade"] == 1731
    assert d["duplicatas"]["copias_extras"] == 12
    assert d["pdays"]["qtd_999"] == 39673
    assert d["pdays"]["max_pdays_real"] == 27
    assert abs(d["acuracia_sempre_no"] - 0.8873) < 1e-4
    assert d["duration"]["media_segundos_por_classe"]["yes"] > d["duration"]["media_segundos_por_classe"]["no"]


def test_json_salvo_bate_com_recalculo(df_completo, capsys):
    salvo = ler_json(config.ARQ_DIAGNOSTICO)
    novo = diagnosticar(df_completo)
    for chave in ("registros", "alvo", "unknown", "duplicatas", "pdays"):
        assert salvo[chave] == novo[chave]


def test_base_bruta_nao_foi_alterada(df_completo):
    """Impressão digital (SHA-256) do CSV original: qualquer alteração nos dados brutos é detectada."""
    from src.utils import hash_arquivo
    assert hash_arquivo(config.DADOS_BRUTOS) == "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
    assert df_completo.columns[-1] == "y"
