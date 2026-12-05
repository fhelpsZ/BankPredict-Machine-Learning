"""Pré-processamento do BankPredict.

Aproveita a ideia do script original (flag de pdays + ColumnTransformer), mas
agora em FUNÇÕES reutilizáveis, e com o tratamento de atributos DENTRO do
Pipeline. Assim o modelo salvo aceita um registro "cru" (como o usuário digita)
e aplica exatamente as mesmas transformações aprendidas no treino.

Decisões (detalhadas em reports/relatorio_analise.md):
  * `duration` é removido (vazamento: só se sabe depois da ligação).
  * `pdays == 999` NÃO é "999 dias": significa "nunca contatado". Viram duas
    informações: `previously_contacted` (0/1) e `pdays` (dias reais, 0 se nunca
    contatado). A flag carrega o significado; o 0 apenas evita um valor falso.
  * `unknown` é mantido como categoria própria (não é NaN; pode ser informativo,
    ex.: 20,87% em `default`). Imputar pela moda inventaria informação.
  * Imputers (mediana / mais frequente) ficam como rede de segurança para
    valores ausentes em produção; na base de treino não há nulos.
  * OneHotEncoder(handle_unknown="ignore"): categoria nova na aplicação não
    quebra o modelo (vira vetor de zeros).
  * StandardScaler nas numéricas: necessário para a Regressão Logística;
    inofensivo para árvores. Mesmo pré-processador em todos os experimentos
    => comparação justa.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def separar_x_y(df: pd.DataFrame, colunas_removidas=()):
    """Separa X e y; remove `duration` (vazamento) e colunas extras pedidas."""
    y = df[config.COLUNA_ALVO].map({"no": 0, "yes": 1})
    if y.isnull().any():
        raise ValueError("A coluna-alvo tem valores diferentes de 'yes'/'no'.")
    descartar = [config.COLUNA_ALVO, *config.COLUNAS_VAZAMENTO, *colunas_removidas]
    X = df.drop(columns=[c for c in descartar if c in df.columns])
    return X, y.astype(int)


def adicionar_atributos(X: pd.DataFrame) -> pd.DataFrame:
    """Transformação SEM estado (não aprende nada dos dados -> sem vazamento).

    Cria `previously_contacted` e troca o 999 de `pdays` por 0.
    """
    X = X.copy()
    contatado = X["pdays"] != config.VALOR_PDAYS_SEM_CONTATO
    X["previously_contacted"] = contatado.astype(int)
    X["pdays"] = X["pdays"].where(contatado, 0)
    return X


def identificar_colunas(X: pd.DataFrame):
    """Retorna (numéricas, categóricas) dos atributos JÁ com previously_contacted."""
    X_tmp = adicionar_atributos(X.head(5))
    numericas = X_tmp.select_dtypes(include="number").columns.tolist()
    categoricas = [c for c in X_tmp.columns if c not in numericas]
    return numericas, categoricas


def construir_preprocessador(numericas, categoricas) -> ColumnTransformer:
    pipe_num = Pipeline([
        ("imputador", SimpleImputer(strategy="median")),
        ("escalonador", StandardScaler()),
    ])
    pipe_cat = Pipeline([
        ("imputador", SimpleImputer(strategy="most_frequent")),
        ("codificador", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numerico", pipe_num, numericas),
        ("categorico", pipe_cat, categoricas),
    ])


def construir_pipeline(estimador, X_referencia: pd.DataFrame) -> Pipeline:
    """Pipeline completo: atributos -> pré-processamento -> estimador.

    `X_referencia` só serve para descobrir os NOMES/tipos das colunas (não
    aprende estatística nenhuma; o fit acontece depois, só no treino).
    """
    numericas, categoricas = identificar_colunas(X_referencia)
    return Pipeline([
        ("atributos", FunctionTransformer(adicionar_atributos)),
        ("preprocessamento", construir_preprocessador(numericas, categoricas)),
        ("modelo", estimador),
    ])


if __name__ == "__main__":
    # Demonstração rápida (equivalente ao script original, agora reutilizável)
    from src.utils import carregar_base
    from src.divisao_dados import dividir_treino_teste

    df = carregar_base()
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(df)
    num, cat = identificar_colunas(X_tr)
    print("Numéricas :", num)
    print("Categóricas:", cat)
    pipe = construir_pipeline(estimador="passthrough", X_referencia=X_tr)
    prep = pipe[:-1].fit(X_tr)
    print("Treino transformado:", prep.transform(X_tr).shape)
    print("Teste  transformado:", prep.transform(X_te).shape)
