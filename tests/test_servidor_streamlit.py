"""Sobe o servidor Streamlit DE VERDADE (processo separado) e consulta o endpoint de saúde."""
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from src import config

pytestmark = pytest.mark.skipif(not config.ARQ_MODELO.exists(), reason="Gere o modelo antes")


def _porta_livre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_streamlit_inicia_e_responde():
    porta = _porta_livre()
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(config.RAIZ / "app.py"), "--server.headless", "true",
         "--server.port", str(porta), "--browser.gatherUsageStats", "false"],
        cwd=config.RAIZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        corpo, limite = None, time.time() + 60
        while time.time() < limite and corpo is None:
            assert proc.poll() is None, proc.stdout.read().decode()[-800:]
            try:
                corpo = urllib.request.urlopen(f"http://127.0.0.1:{porta}/_stcore/health", timeout=2).read().decode()
            except OSError:
                time.sleep(1)
        assert corpo == "ok"
    finally:
        proc.terminate()
        proc.wait(timeout=15)
