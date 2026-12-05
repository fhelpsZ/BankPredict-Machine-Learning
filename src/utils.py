"""Funções utilitárias compartilhadas (carregamento, JSON, hash, versões)."""
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd

from src import config


def carregar_base(caminho: Path = config.DADOS_BRUTOS) -> pd.DataFrame:
    """Lê o CSV bruto do Bank Marketing (separador ';'). Nunca altera o arquivo."""
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Base não encontrada em {caminho}. Coloque 'bank-additional-full.csv' "
            "em data/raw/ (veja o README)."
        )
    return pd.read_csv(caminho, sep=config.SEPARADOR_CSV)


def salvar_json(obj, caminho: Path) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_converter_json)


def ler_json(caminho: Path):
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def _converter_json(o):
    """Converte tipos numpy/pandas para tipos nativos que o JSON aceita."""
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Tipo não serializável: {type(o)}")


def hash_indices(indices) -> str:
    """SHA-256 dos índices ORDENADOS: prova que dois conjuntos são idênticos."""
    texto = ",".join(str(int(i)) for i in sorted(indices))
    return hashlib.sha256(texto.encode()).hexdigest()


def hash_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def versoes_dependencias() -> dict:
    """Versões das bibliotecas que influenciam o modelo salvo."""
    import joblib, numpy, sklearn
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": numpy.__version__,
        "joblib": joblib.__version__,
    }
