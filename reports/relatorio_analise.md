# BankPredict — Relatório técnico

Todos os números abaixo vêm de execuções reais (`reports/resultados_experimentos.csv`,
`reports/diagnostico_dados.json`, `reports/metricas_modelo_final.json`). Tempos de treino foram medidos
numa máquina de 1 núcleo (venv limpo, Python 3.12.3, pandas 3.1.1, scikit-learn 1.9.1) e **variam no seu notebook**.

## 1. Problema e base
Classificação binária: prever se um cliente adere (`yes`) ou não (`no`) a um depósito a prazo.
Base **Bank Marketing (UCI)**, `bank-additional-full.csv`: **41.188 registros, 21 colunas** (20 preditoras + `y`).
Classes: 36.548 `no` (88,73%) e 4.640 `yes` (11,27%). Nulos do pandas: 0.

## 2. Análise exploratória
- **`unknown` não é nulo.** Colunas: `default` 8.597 (20,87%), `education` 1.731 (4,20%), `housing` e `loan` 990 (2,40%),
  `job` 330 (0,80%), `marital` 80 (0,19%). Decisão: **manter como categoria própria**. Em `default`, a taxa de `yes` é 12,88% (`no`),
  5,15% (`unknown`) e 0% (`yes`, só 3 registros): o `unknown` carrega sinal. Imputar pela moda inventaria informação.
- **`pdays = 999`** em 39.673 registros (96,32%) significa "nunca contatado". Adesão: 9,26% (nunca contatado) vs 63,83% (já contatado).
  Representação: `previously_contacted` (0/1) + `pdays` (dias reais, 0 se nunca contatado). Máximo real: 27 dias.
  Consistência confirmada nos dados: nunca contatado ⇒ `previous=0` e `poutcome=nonexistent` (usada na validação do app).
- **Duplicatas:** 24 linhas envolvidas, **12 cópias extras (0,029%)**. Mantidas: sem coluna de identificação, linhas idênticas podem ser clientes
  distintos; o impacto (≤0,03%) é desprezível. Decisão documentada, não automática.
- **`duration`** (duração da ligação): média 553 s para `yes` vs 221 s para `no`. É conhecida só **depois** do contato ⇒ **vazamento**;
  removida do modelo e do app. (Modelos com `duration` pareceriam melhores e seriam inúteis para prever antes de ligar.)
- **Colinearidade:** `nr.employed` tem correlação 0,945 com `euribor3m` e 0,907 com `emp.var.rate` — motivo da escolha para o Exp. 4.

## 3. Pré-processamento (`src/preprocessamento.py`)
Tudo dentro de um `Pipeline`: `FunctionTransformer` (flag de pdays) → `ColumnTransformer` (numéricas: mediana + `StandardScaler`;
categóricas: moda + `OneHotEncoder(handle_unknown="ignore")`) → estimador. O ajuste ocorre só no treino; o teste só passa por `transform`
(há teste automatizado provando que a média do escalonador é a do treino). Imputers são rede de segurança para produção (a base não tem nulos).

## 4. Divisão e metodologia
80/20 estratificada, `random_state=42`: **32.950 treino / 8.238 teste** (11,27% `yes` em ambos). O hash SHA-256 dos índices de teste é idêntico
nos 6 experimentos (verificado por `assert` e salvo na coluna `hash_teste`). Hiperparâmetros fixos, sem busca; a **escolha do modelo usa só
validação cruzada (5 folds) dentro do treino**. Oversampling no Exp. 6 é aplicado dentro de cada fold (a validação nunca recebe linhas duplicadas).

## 5. Resultados (conjunto de teste, limiar 0,5)
Referência "sempre prevê `no`": acurácia **88,74%**, recall 0, F1 0 — a acurácia sozinha engana.

| Exp | Algoritmo | Alteração | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Treino (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Regressão Logística | baseline | 0,9008 | 0,688 | 0,219 | 0,332 | 0,801 | 0,466 | 0,43 |
| 2 | Random Forest | só algoritmo | 0,9023 | 0,676 | 0,254 | 0,370 | 0,805 | 0,488 | 4,45 |
| 3 | Gradient Boosting | só algoritmo | 0,9014 | 0,677 | 0,239 | 0,354 | 0,812 | 0,485 | 7,91 |
| 4 | Reg. Logística | **dados:** sem `nr.employed` | 0,9017 | 0,697 | 0,225 | 0,340 | 0,801 | 0,466 | 0,28 |
| 5 | Reg. Logística | **dados:** 50% do treino | 0,9019 | 0,699 | 0,227 | 0,343 | 0,801 | 0,463 | 0,17 |
| 6 | Reg. Logística | **dados:** oversampling de `yes` | 0,8364 | 0,370 | 0,643 | 0,470 | 0,801 | 0,460 | 0,68 |

Matrizes de confusão (TN/FP/FN/TP): Exp1 7218/92/725/203 · Exp2 7197/113/692/236 · Exp3 7204/106/706/222 · Exp4 7219/91/719/209 · Exp5 7219/91/717/211 · Exp6 6293/1017/331/597.

Validação cruzada no treino (média ± dp): PR-AUC 0,449±0,012 / 0,465±0,014 / 0,462±0,013 / 0,449±0,012 / 0,440±0,019 / 0,444±0,011;
F1 0,339 / 0,354 / 0,355 / 0,340 / 0,332 / **0,449±0,0035** (Exp 1→6).

## 6. Interpretação (sem exagerar)
- **Exp 2 e 3 (algoritmo):** ganho pequeno de PR-AUC (+0,02) e F1 (+0,02–0,04) sobre o baseline. Com `duration` fora, o problema é intrinsecamente difícil
  (PR-AUC ≈ 0,47–0,49) e modelos mais complexos ajudam pouco.
- **Exp 4 (sem `nr.employed`):** ROC-AUC e PR-AUC praticamente idênticos (0,801/0,466 → 0,801/0,466). A variável é redundante com `euribor3m`/`emp.var.rate`.
  Variações de F1 (+0,008) estão dentro do ruído da CV (dp ≈ 0,016): **não** afirmamos melhora.
- **Exp 5 (50% dos dados):** praticamente não piora (PR-AUC 0,466→0,463). A regressão logística, com poucos parâmetros, satura cedo: mais dados quase
  não ajudam esse modelo (alto viés). Não vale generalizar para modelos mais flexíveis.
- **Exp 6 (balanceamento):** PR-AUC e ROC-AUC não mudam (a capacidade de **ordenar** clientes é a mesma); o que muda é o **ponto de operação**:
  recall 0,219→0,643 e F1 0,332→0,470, ao custo de precision 0,688→0,370, acurácia 0,901→0,836 e 1.017 falsos positivos. Sem balanceamento, o
  limiar 0,5 é conservador demais para a classe rara.

## 7. Seleção do modelo final
**Escolhido: Exp 6 (Regressão Logística + oversampling aleatório no treino)**, `models/modelo_final.joblib`, versão `exp6-82ac0d4e6e`.
Sustentação (só CV do treino): F1 médio 0,449±0,0035 contra ≤0,355 dos demais (diferença de 0,094, cerca de 6× o desvio-padrão da CV dos concorrentes, ≈0,015); recall CV 0,620 vs ≤0,245. No teste: F1 0,470, recall 0,643.

**Transparência sobre o critério.** A primeira regra (PR-AUC da CV como critério principal) selecionaria o Exp 3 (Gradient Boosting) por 0,001 de F1,
diferença estatisticamente nula frente ao Exp 2. Ao ver a CV (nunca o teste), percebemos que o PR-AUC não distingue os modelos e que o app devolve uma
**classe** no limiar 0,5, então passamos a avaliar o F1 nesse ponto. A mudança foi feita *depois* de ver a CV; está registrada em
`src/treinamento_final.py` e `python -m src.treinamento_final --criterio pr_auc_cv` reproduz a escolha alternativa.

**Pontos positivos:** encontra 64% dos clientes interessados (vs ~22–25%), modelo simples, interpretável, rápido, arquivo de ~3 KB.
**Custos/limitações:** só 37% dos clientes sinalizados realmente aderem (precision 0,370); 1.017 contatos "desperdiçados" no teste. Sem uma matriz de custos
(quanto custa uma ligação vs o ganho de um depósito), não é possível dizer qual ponto de operação é economicamente ótimo. Alternativa fora do escopo: ajustar o limiar
de decisão em um conjunto de validação.

## 8. MLOps (o que existe e o que NÃO existe)
Fluxo: dados → diagnóstico → pré-processamento → divisão → experimentos → avaliação → seleção → Pipeline → artefato `.joblib` → app → `logs/predicoes.csv`.
Registramos hiperparâmetros, semente, tamanho de treino/teste, métricas, tempo, hash do teste, hash e versão do modelo, versões das bibliotecas
(`models/modelo_final_metadata.json`). **Não** usamos MLflow/Docker/CI: seria enfeite neste escopo. O app **nunca treina**.

## 9. Limitações conhecidas
1. Dados de uma campanha portuguesa de 2008–2010; padrões podem não valer hoje nem para outros bancos.
2. Indicadores macroeconômicos descrevem o período, não o cliente; combinações irreais digitadas no app geram previsões sem sentido.
3. O modelo final foi treinado só nos 80% de treino (para que as métricas descrevam exatamente o artefato); não foi retreinado com 100% dos dados.
4. Um único split e uma única semente no teste; diferenças < ~0,02 entre experimentos não são conclusivas.
5. Probabilidades do Exp 6 estão **infladas** pelo oversampling (não são calibradas): 61% não significa 61% de chance real. Servem para ordenar/classificar.
6. Oversampling por duplicação não adiciona informação nova; foi implementado com `sklearn.utils.resample` (equivalente ao `RandomOverSampler`), sem a dependência `imbalanced-learn`.
7. Não há análise de justiça/viés (idade, estado civil) nem monitoramento de deriva.
8. Tempos de treino citados foram medidos fora da sua máquina.
