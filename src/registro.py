"""Registro das previsões em logs/predicoes.csv (append, nunca sobrescreve).

Falhas NÃO são engolidas: qualquer problema de escrita levanta
`RegistroPredicaoErro`, e o app mostra o erro ao usuário.
"""
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import fcntl
except ImportError:  # Windows: sem trava (o projeto é pensado para Linux)
    fcntl = None

from src import config

COLUNAS_LOG = ["data_hora", "experimento_id", "versao_modelo",
               "dados_entrada_json", "classe_prevista", "probabilidade_yes"]


class RegistroPredicaoErro(RuntimeError):
    """Não foi possível gravar a previsão no arquivo de log."""


def agora_fortaleza() -> datetime:
    return datetime.now(ZoneInfo(config.FUSO_HORARIO))


def registrar_predicao(entrada: dict, classe_prevista: str, probabilidade_yes: float,
                       experimento_id: int, versao_modelo: str,
                       caminho: Path = None, agora: datetime = None) -> dict:
    """Acrescenta UMA linha ao CSV. Cria pasta/arquivo/cabeçalho se necessário."""
    caminho = Path(caminho or config.ARQ_LOG_PREDICOES)  # resolvido na chamada (facilita testes)
    agora = agora or agora_fortaleza()
    linha = {
        "data_hora": agora.isoformat(timespec="seconds"),
        "experimento_id": experimento_id,
        "versao_modelo": versao_modelo,
        "dados_entrada_json": json.dumps(entrada, ensure_ascii=False, sort_keys=True, default=str),
        "classe_prevista": classe_prevista,
        "probabilidade_yes": round(float(probabilidade_yes), 6),
    }
    try:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        # "a+" cria se não existir, permite ler o cabeçalho e SEMPRE escreve no fim (acumulativo).
        with open(caminho, "a+", encoding="utf-8", newline="") as f:
            if fcntl is not None:                 # Linux/macOS: trava contra escrita simultânea
                fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            primeira = f.readline()
            if primeira.strip():
                cabecalho = next(csv.reader([primeira]), [])
                if cabecalho != COLUNAS_LOG:
                    raise RegistroPredicaoErro(
                        f"Cabeçalho inesperado em {caminho}: {cabecalho}. Esperado: {COLUNAS_LOG}")
            escritor = csv.DictWriter(f, fieldnames=COLUNAS_LOG)
            if not primeira.strip():
                escritor.writeheader()
            escritor.writerow(linha)
            f.flush()
    except RegistroPredicaoErro:
        raise
    except OSError as e:
        raise RegistroPredicaoErro(f"Falha ao gravar o registro em {caminho}: {e}") from e
    return linha
