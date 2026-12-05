#!/usr/bin/env bash
# Executa o fluxo completo, na ordem: diagnóstico -> divisão -> experimentos -> avaliação -> modelo final -> testes
set -euo pipefail
cd "$(dirname "$0")"
python -m src.diagnostico_dados
python -m src.divisao_dados
python -m src.experimentos        # ~2-6 min em CPU modesta (o Gradient Boosting com CV é o mais lento)
python -m src.avaliacao
python -m src.treinamento_final   # critério padrão: f1_cv (veja o relatório)
python -m pytest tests -q
echo "Pronto. Para abrir o app:  streamlit run app.py"
