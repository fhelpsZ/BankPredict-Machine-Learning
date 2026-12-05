import pytest

from src.predicao import verificar_compatibilidade


def test_versao_menor_diferente_gera_erro_claro():
    with pytest.raises(RuntimeError, match="requirements.txt"):
        verificar_compatibilidade({"versoes_dependencias": {"scikit-learn": "0.99.0"}})


def test_mesma_versao_ou_ausente_nao_gera_erro():
    import sklearn
    verificar_compatibilidade({"versoes_dependencias": {"scikit-learn": sklearn.__version__}})
    verificar_compatibilidade({})


def test_patch_diferente_gera_so_aviso():
    import sklearn
    maior, menor = sklearn.__version__.split(".")[:2]
    with pytest.warns(UserWarning):
        verificar_compatibilidade({"versoes_dependencias": {"scikit-learn": f"{maior}.{menor}.99"}})
