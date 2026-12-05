# 🏦 BankPredict

Projeto de Machine Learning + MLOps (acadêmico): prevê se um cliente bancário **aderirá a um depósito a prazo**, usando a base
**Bank Marketing** (UCI Machine Learning Repository, `bank-additional-full.csv`; Moro, Cortez & Rita, 2014).

- **Problema:** classificação binária. Alvo `y`: `yes` (aderiu) / `no` (não aderiu).
- **Base:** 41.188 registros, 21 colunas (20 preditoras + alvo); 88,73% `no` e 11,27% `yes` (desbalanceada).
- **Decisão-chave:** `duration` (duração da ligação) é **removida**: só é conhecida depois do contato (vazamento de dados).
- O modelo estima uma classe/probabilidade a partir de padrões históricos; **não garante** o comportamento de um cliente.

**Novo na equipe? Comece por [`material_equipe/LEIA_PRIMEIRO.md`](material_equipe/LEIA_PRIMEIRO.md).**

Relatório completo: [`reports/relatorio_analise.md`](reports/relatorio_analise.md) ·
Roteiro de fala: [`reports/roteiro_apresentacao.md`](reports/roteiro_apresentacao.md) ·
Perguntas da defesa: [`material_equipe/PERGUNTAS_E_RESPOSTAS_DEFESA.md`](material_equipe/PERGUNTAS_E_RESPOSTAS_DEFESA.md) · Comandos: [`material_equipe/COMANDOS_EXECUCAO.md`](material_equipe/COMANDOS_EXECUCAO.md)

## Estrutura
```text
BankPredict/
├── data/raw/bank-additional-full.csv     # base bruta (nunca alterada)
├── data/processed/                       # índices treino/teste, probabilidades do teste
├── src/
│   ├── config.py                         # caminhos, semente, constantes (um lugar só)
│   ├── utils.py                          # leitura, JSON, hashes, versões
│   ├── analise_inicial.py                # scri# BankPredict — Machine Learning e MLOps

Projeto individual de Machine Learning desenvolvido em Python para prever a adesão de clientes bancários a depósitos a prazo, utilizando a base **Bank Marketing**, disponibilizada no UCI Machine Learning Repository.

O projeto percorre o ciclo de desenvolvimento de uma solução de Machine Learning: análise de dados, pré-processamento, treinamento e comparação de modelos, avaliação, persistência do modelo, disponibilização de previsões e registro das inferências.

## Objetivo

Desenvolver um modelo de classificação binária capaz de estimar se um cliente bancário aderirá (`yes`) ou não (`no`) a uma oferta de depósito a prazo.

**Características do projeto:**
- 41.188 registros e 20 variáveis preditoras.
- Dados com classes desbalanceadas: 88,73% `no` e 11,27% `yes`.
- Seis experimentos de Machine Learning.
- Pipeline de pré-processamento e treinamento.
- Modelo persistido com Joblib.
- Aplicação interativa desenvolvida com Streamlit.
- Registro das previsões em arquivo CSV.
- 57 testes automatizados com Pytest.

## Decisão importante: prevenção de vazamento de dados

A variável `duration`, que representa a duração da ligação telefônica, foi removida.

Essa informação só é conhecida depois que o contato acontece. Utilizá-la em um modelo destinado a apoiar decisões anteriores ao contato poderia produzir uma avaliação artificialmente otimista.

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Pytest
- Git e GitHub

## Estrutura do projeto

```text
BankPredict/
├── data/
│   ├── raw/                 # Base de dados original
│   └── processed/           # Dados e resultados processados
├── src/                     # Código de análise, treinamento e previsão
├── models/                  # Modelo treinado e metadados
├── reports/                 # Métricas, gráficos e relatórios
├── material_equipe/         # Documentação técnica e validação
├── tests/                   # Testes automatizados
├── app.py                   # Aplicação Streamlit
├── run_pipeline.sh          # Execução do pipeline
├── requirements.txt         # Dependências do projeto
└── requirements-lock.txt    # Versões instaladas e validadas
```

## Como executar

### 1. Preparar o ambiente

Requisitos: Python 3.12.

```bash
git clone https://github.com/fhelpsZ/BankPredict-Machine-Learning.git
cd BankPredict-Machine-Learning

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Executar o pipeline

```bash
python -m src.diagnostico_dados
python -m src.divisao_dados
python -m src.experimentos
python -m src.avaliacao
python -m src.treinamento_final
```

Para executar os testes:

```bash
python -m pytest tests -q
```

Para iniciar a aplicação:

```bash
streamlit run app.py
```

A aplicação ficará disponível em `http://localhost:8501`.

Também é possível executar as etapas do pipeline pelo script:

```bash
./run_pipeline.sh
```

## Resultados

A avaliação foi realizada em um conjunto de teste com 8.238 registros.

| Métrica | Baseline | Modelo final — Exp 6 |
|---|---:|---:|
| F1-score | 0,332 | 0,470 |
| Recall | 0,219 | 0,643 |
| Precision | — | 0,370 |

A acurácia isolada não é suficiente para avaliar esse problema, devido ao desbalanceamento das classes. Por isso, também são consideradas métricas como Recall, Precision, F1-score e PR-AUC.

## Limitações

- A base representa dados históricos de 2008 a 2010.
- As probabilidades produzidas pelo modelo não foram calibradas.
- A precisão do modelo ainda apresenta limitações.
- A avaliação utiliza um único conjunto de teste.
- O sistema não possui autenticação nem rotação automática dos registros.
- Não foi realizada implantação em serviço externo.

## Reprodutibilidade e qualidade

O projeto foi validado em ambiente virtual limpo, com versões de dependências fixadas. O relatório técnico registra a reprodução do pipeline e dos resultados.

A suíte automatizada possui **57 testes aprovados**, cobrindo componentes do projeto e verificações de funcionamento.

## Autor

**Fillipe Melo da Cruz**

Estudante de Tecnologia em Inteligência Artificial, com interesse em Machine Learning, Python, desenvolvimento Back-end e Engenharia de Dados.

GitHub: [@fhelpsZ](https://github.com/fhelpsZ)# BankPredict — Machine Learning e MLOps

Projeto individual de Machine Learning desenvolvido em Python para prever a adesão de clientes bancários a depósitos a prazo, utilizando a base **Bank Marketing**, disponibilizada no UCI Machine Learning Repository.

O projeto percorre o ciclo de desenvolvimento de uma solução de Machine Learning: análise de dados, pré-processamento, treinamento e comparação de modelos, avaliação, persistência do modelo, disponibilização de previsões e registro das inferências.

## Objetivo

Desenvolver um modelo de classificação binária capaz de estimar se um cliente bancário aderirá (`yes`) ou não (`no`) a uma oferta de depósito a prazo.

**Características do projeto:**
- 41.188 registros e 20 variáveis preditoras.
- Dados com classes desbalanceadas: 88,73% `no` e 11,27% `yes`.
- Seis experimentos de Machine Learning.
- Pipeline de pré-processamento e treinamento.
- Modelo persistido com Joblib.
- Aplicação interativa desenvolvida com Streamlit.
- Registro das previsões em arquivo CSV.
- 57 testes automatizados com Pytest.

## Decisão importante: prevenção de vazamento de dados

A variável `duration`, que representa a duração da ligação telefônica, foi removida.

Essa informação só é conhecida depois que o contato acontece. Utilizá-la em um modelo destinado a apoiar decisões anteriores ao contato poderia produzir uma avaliação artificialmente otimista.

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Pytest
- Git e GitHub

## Estrutura do projeto

```text
BankPredict/
├── data/
│   ├── raw/                 # Base de dados original
│   └── processed/           # Dados e resultados processados
├── src/                     # Código de análise, treinamento e previsão
├── models/                  # Modelo treinado e metadados
├── reports/                 # Métricas, gráficos e relatórios
├── material_equipe/         # Documentação técnica e validação
├── tests/                   # Testes automatizados
├── app.py                   # Aplicação Streamlit
├── run_pipeline.sh          # Execução do pipeline
├── requirements.txt         # Dependências do projeto
└── requirements-lock.txt    # Versões instaladas e validadas
```

## Como executar

### 1. Preparar o ambiente

Requisitos: Python 3.12.

```bash
git clone https://github.com/fhelpsZ/BankPredict-Machine-Learning.git
cd BankPredict-Machine-Learning

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Executar o pipeline

```bash
python -m src.diagnostico_dados
python -m src.divisao_dados
python -m src.experimentos
python -m src.avaliacao
python -m src.treinamento_final
```

Para executar os testes:

```bash
python -m pytest tests -q
```

Para iniciar a aplicação:

```bash
streamlit run app.py
```

A aplicação ficará disponível em `http://localhost:8501`.

Também é possível executar as etapas do pipeline pelo script:

```bash
./run_pipeline.sh
```

## Resultados

A avaliação foi realizada em um conjunto de teste com 8.238 registros.

| Métrica | Baseline | Modelo final — Exp 6 |
|---|---:|---:|
| F1-score | 0,332 | 0,470 |
| Recall | 0,219 | 0,643 |
| Precision | — | 0,370 |

A acurácia isolada não é suficiente para avaliar esse problema, devido ao desbalanceamento das classes. Por isso, também são consideradas métricas como Recall, Precision, F1-score e PR-AUC.

## Limitações

- A base representa dados históricos de 2008 a 2010.
- As probabilidades produzidas pelo modelo não foram calibradas.
- A precisão do modelo ainda apresenta limitações.
- A avaliação utiliza um único conjunto de teste.
- O sistema não possui autenticação nem rotação automática dos registros.
- Não foi realizada implantação em serviço externo.

## Reprodutibilidade e qualidade

O projeto foi validado em ambiente virtual limpo, com versões de dependências fixadas. O relatório técnico registra a reprodução do pipeline e dos resultados.

A suíte automatizada possui **57 testes aprovados**, cobrindo componentes do projeto e verificações de funcionamento.

## Autor

**Fillipe Melo da Cruz**

Estudante de Tecnologia em Inteligência Artificial, com interesse em Machine Learning, Python, desenvolvimento Back-end e Engenharia de Dados.

GitHub: [@fhelpsZ](pt original (preservado)
│   ├── diagnostico_dados.py              # unknown, duplicatas, pdays, duration, correlações
│   ├── preprocessamento.py               # Pipeline: atributos -> ColumnTransformer -> modelo
│   ├── divisao_dados.py                  # split 80/20 estratificado, seed 42
│   ├── experimentos.py                   # 6 experimentos + validação cruzada (só no treino)
│   ├── avaliacao.py                      # métricas e gráficos
│   ├── treinamento_final.py              # seleção + treino final + joblib + metadados
│   ├── predicao.py                       # carrega modelo, valida entrada, prevê
│   └── registro.py                       # log de previsões (fuso America/Fortaleza)
├── models/modelo_final.joblib (+ _metadata.json)
├── reports/                              # resultados, métricas, figuras, relatório
├── logs/predicoes.csv                    # criado pelo app
├── tests/                                # pytest (57 testes)
├── app.py                                # Streamlit (só usa o modelo salvo)
├── apresentacao/                         # Slides.pptx, gerador (JS), dados dos slides, capturas reais do app
├── material_equipe/                      # LEIA_PRIMEIRO, guia, divisão de tarefas, roteiro de estudo, Q&A, comandos
├── run_pipeline.sh · requirements.txt (+ requirements-lock.txt) · Slides.pdf
```

## Ambiente (Linux, Python 3.12)
```bash
cd BankPredict
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
> Versões **exatas** validadas em `requirements.txt` (`requirements-lock.txt` = `pip freeze` completo). `scikit-learn==1.9.1` é obrigatório: o `.joblib` foi gerado com ele.

## Como executar (da raiz do projeto, venv ativo)
```bash
python -m src.diagnostico_dados     # 1. análise dos dados -> reports/diagnostico_dados.json + figuras
python -m src.divisao_dados         # 2. split fixo -> data/processed/indices_treino_teste.json
python -m src.experimentos          # 3. 6 experimentos -> reports/resultados_experimentos.csv (alguns minutos)
python -m src.avaliacao             # 4. gráficos comparativos em reports/figuras/
python -m src.treinamento_final     # 5. esc# BankPredict — Machine Learning e MLOps

Projeto individual de Machine Learning desenvolvido em Python para prever a adesão de clientes bancários a depósitos a prazo, utilizando a base **Bank Marketing**, disponibilizada no UCI Machine Learning Repository.

O projeto percorre o ciclo de desenvolvimento de uma solução de Machine Learning: análise de dados, pré-processamento, treinamento e comparação de modelos, avaliação, persistência do modelo, disponibilização de previsões e registro das inferências.

## Objetivo

Desenvolver um modelo de classificação binária capaz de estimar se um cliente bancário aderirá (`yes`) ou não (`no`) a uma oferta de depósito a prazo.

**Características do projeto:**
- 41.188 registros e 20 variáveis preditoras.
- Dados com classes desbalanceadas: 88,73% `no` e 11,27% `yes`.
- Seis experimentos de Machine Learning.
- Pipeline de pré-processamento e treinamento.
- Modelo persistido com Joblib.
- Aplicação interativa desenvolvida com Streamlit.
- Registro das previsões em arquivo CSV.
- 57 testes automatizados com Pytest.

## Decisão importante: prevenção de vazamento de dados

A variável `duration`, que representa a duração da ligação telefônica, foi removida.

Essa informação só é conhecida depois que o contato acontece. Utilizá-la em um modelo destinado a apoiar decisões anteriores ao contato poderia produzir uma avaliação artificialmente otimista.

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Pytest
- Git e GitHub

## Estrutura do projeto

```text
BankPredict/
├── data/
│   ├── raw/                 # Base de dados original
│   └── processed/           # Dados e resultados processados
├── src/                     # Código de análise, treinamento e previsão
├── models/                  # Modelo treinado e metadados
├── reports/                 # Métricas, gráficos e relatórios
├── material_equipe/         # Documentação técnica e validação
├── tests/                   # Testes automatizados
├── app.py                   # Aplicação Streamlit
├── run_pipeline.sh          # Execução do pipeline
├── requirements.txt         # Dependências do projeto
└── requirements-lock.txt    # Versões instaladas e validadas
```

## Como executar

### 1. Preparar o ambiente

Requisitos: Python 3.12.

```bash
git clone https://github.com/fhelpsZ/BankPredict-Machine-Learning.git
cd BankPredict-Machine-Learning

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Executar o pipeline

```bash
python -m src.diagnostico_dados
python -m src.divisao_dados
python -m src.experimentos
python -m src.avaliacao
python -m src.treinamento_final
```

Para executar os testes:

```bash
python -m pytest tests -q
```

Para iniciar a aplicação:

```bash
streamlit run app.py
```

A aplicação ficará disponível em `http://localhost:8501`.

Também é possível executar as etapas do pipeline pelo script:

```bash
./run_pipeline.sh
```

## Resultados

A avaliação foi realizada em um conjunto de teste com 8.238 registros.

| Métrica | Baseline | Modelo final — Exp 6 |
|---|---:|---:|
| F1-score | 0,332 | 0,470 |
| Recall | 0,219 | 0,643 |
| Precision | — | 0,370 |

A acurácia isolada não é suficiente para avaliar esse problema, devido ao desbalanceamento das classes. Por isso, também são consideradas métricas como Recall, Precision, F1-score e PR-AUC.

## Limitações

- A base representa dados históricos de 2008 a 2010.
- As probabilidades produzidas pelo modelo não foram calibradas.
- A precisão do modelo ainda apresenta limitações.
- A avaliação utiliza um único conjunto de teste.
- O sistema não possui autenticação nem rotação automática dos registros.
- Não foi realizada implantação em serviço externo.

## Reprodutibilidade e qualidade

O projeto foi validado em ambiente virtual limpo, com versões de dependências fixadas. O relatório técnico registra a reprodução do pipeline e dos resultados.

A suíte automatizada possui **57 testes aprovados**, cobrindo componentes do projeto e verificações de funcionamento.

## Autor

**Fillipe Melo da Cruz**

Estudante de Tecnologia em Inteligência Artificial, com interesse em Machine Learning, Python, desenvolvimento Back-end e Engenharia de Dados.

GitHub: [@fhelpsZ](https://github.com/fhelpsZ)sts -q           # 6. testes
streamlit run app.py                # 7. aplicação (http://localhost:8501)
```
Tudo de uma vez: `./run_pipeline.sh`. Critério alternativo de seleção: `python -m src.treinamento_final --criterio pr_auc_cv`.

Confirmar o registro: use o app, clique em **Pre
