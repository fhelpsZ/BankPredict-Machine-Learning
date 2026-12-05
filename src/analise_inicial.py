
import pandas as pd

# Caminho da base
caminho = "data/raw/bank-additional-full.csv"

# Carregamento dos dados
df = pd.read_csv(caminho, sep=";")

print("\n========== DIMENSÕES DA BASE ==========")
print(df.shape)

print("\n========== PRIMEIRAS OBSERVAÇÕES ==========")
print(df.head())

print("\n========== COLUNAS ==========")
print(df.columns.tolist())

print("\n========== TIPOS DE DADOS ==========")
print(df.dtypes)

print("\n========== VALORES AUSENTES ==========")
print(df.isnull().sum())

print("\n========== DISTRIBUIÇÃO DA VARIÁVEL ALVO ==========")
print(df["y"].value_counts())

print("\n========== ESTATÍSTICAS ==========")
print(df.describe(include="all").T)
