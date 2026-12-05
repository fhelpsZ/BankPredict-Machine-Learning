"""Fixtures compartilhadas. Usamos uma AMOSTRA estratificada para os testes serem rápidos."""
import pytest
from sklearn.model_selection import train_test_split

from src import config
from src.utils import carregar_base


@pytest.fixture(scope="session")
def df_completo():
    return carregar_base()


@pytest.fixture(scope="session")
def df_amostra(df_completo):
    amostra, _ = train_test_split(df_completo, train_size=4000, stratify=df_completo[config.COLUNA_ALVO],
                                  random_state=config.SEMENTE)
    return amostra


@pytest.fixture
def registro_valido():
    """Um cliente plausível, no formato 'cru' que o app envia ao modelo (sem duration)."""
    return {"age": 40, "job": "admin.", "marital": "married", "education": "university.degree",
            "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "may",
            "day_of_week": "mon", "campaign": 2, "pdays": 999, "previous": 0, "poutcome": "nonexistent",
            "emp.var.rate": 1.1, "cons.price.idx": 93.994, "cons.conf.idx": -36.4,
            "euribor3m": 4.857, "nr.employed": 5191.0}
