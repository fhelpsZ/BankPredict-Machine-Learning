"""Diagnóstico da base (estrutura, unknown, duplicatas, pdays, duration).

Evolução do script original: a lógica de investigação foi mantida (unknown,
duplicatas, pdays, categorias, alvo, duration), mas agora os números ficam
salvos em reports/diagnostico_dados.json e as figuras em reports/figuras/, para
alimentar o relatório e os slides com valores REAIS.

Uso:  python -m src.diagnostico_dados
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.utils import carregar_base, salvar_json


def _titulo(texto: str) -> None:
    print("\n" + "=" * 60 + f"\n{texto}\n" + "=" * 60)


def diagnosticar(df: pd.DataFrame) -> dict:
    d = {}
    cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

    # 1. Estrutura -----------------------------------------------------------
    _titulo("1. ESTRUTURA")
    d["registros"], d["colunas"] = int(df.shape[0]), int(df.shape[1])
    d["nulos_pandas_total"] = int(df.isnull().sum().sum())
    d["colunas_categoricas"], d["colunas_numericas"] = cat, num
    print(f"Registros: {d['registros']} | Colunas: {d['colunas']}")
    print(f"Nulos reconhecidos pelo pandas: {d['nulos_pandas_total']}")

    # 2. Alvo ----------------------------------------------------------------
    _titulo("2. VARIÁVEL-ALVO (y)")
    cont = df[config.COLUNA_ALVO].value_counts()
    pct = (cont / len(df) * 100).round(2)
    d["alvo"] = {"contagem": cont.to_dict(), "percentual": pct.to_dict()}
    print(cont.to_string(), "\n", pct.to_string())
    d["acuracia_sempre_no"] = round(float(cont["no"] / len(df)), 4)
    print(f"Acurácia de um modelo que SEMPRE prevê 'no': {d['acuracia_sempre_no']:.2%}")

    # 3. unknown (não é NaN do pandas!) -------------------------------------
    _titulo("3. VALORES 'unknown'")
    unk = {}
    for c in cat:
        n = int((df[c] == "unknown").sum())
        if n:
            unk[c] = {"quantidade": n, "percentual": round(n / len(df) * 100, 2)}
            print(f"{c}: {n} ({n / len(df) * 100:.2f}%)")
    d["unknown"] = unk
    # taxa de adesão entre quem tem unknown em 'default' (pode ser informativo)
    d["taxa_yes_por_default"] = (
        df.groupby("default")[config.COLUNA_ALVO].apply(lambda s: round((s == "yes").mean() * 100, 2)).to_dict()
    )
    print("Taxa de 'yes' por categoria de default:", d["taxa_yes_por_default"])

    # 4. Duplicatas -----------------------------------------------------------
    _titulo("4. REGISTROS DUPLICADOS")
    envolvidas = df[df.duplicated(keep=False)]
    d["duplicatas"] = {
        "linhas_envolvidas": int(len(envolvidas)),
        "copias_extras": int(df.duplicated().sum()),
        "pct_da_base": round(float(df.duplicated().mean() * 100), 4),
        "yes_entre_envolvidas": int((envolvidas[config.COLUNA_ALVO] == "yes").sum()),
    }
    print(d["duplicatas"])

    # 5. pdays ---------------------------------------------------------------
    _titulo("5. pdays (999 = nunca contatado)")
    sem = df["pdays"] == config.VALOR_PDAYS_SEM_CONTATO
    d["pdays"] = {
        "qtd_999": int(sem.sum()),
        "pct_999": round(float(sem.mean() * 100), 2),
        "taxa_yes_nunca_contatado": round(float((df.loc[sem, "y"] == "yes").mean() * 100), 2),
        "taxa_yes_ja_contatado": round(float((df.loc[~sem, "y"] == "yes").mean() * 100), 2),
        "max_pdays_real": int(df.loc[~sem, "pdays"].max()),
    }
    print(d["pdays"])
    d["taxa_yes_por_poutcome"] = (
        df.groupby("poutcome")["y"].apply(lambda s: round((s == "yes").mean() * 100, 2)).to_dict()
    )

    # 6. duration (vazamento) -------------------------------------------------
    _titulo("6. duration (vazamento de dados)")
    d["duration"] = {
        "media_segundos_por_classe": df.groupby("y")["duration"].mean().round(1).to_dict(),
        "mediana_segundos_por_classe": df.groupby("y")["duration"].median().round(1).to_dict(),
        "qtd_duration_zero": int((df["duration"] == 0).sum()),
        "yes_com_duration_zero": int(((df["duration"] == 0) & (df["y"] == "yes")).sum()),
    }
    print(d["duration"])

    # 7. Correlação entre indicadores macroeconômicos (justifica Exp. 4) -----
    _titulo("7. CORRELAÇÃO ENTRE ATRIBUTOS NUMÉRICOS")
    macro = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
    corr = df[macro].corr().round(3)
    d["correlacao_macro"] = corr.to_dict()
    d["corr_nr_employed"] = corr["nr.employed"].drop("nr.employed").to_dict()
    print(corr.to_string())

    # 8. Estatísticas descritivas numéricas ---------------------------------
    d["descritivas_numericas"] = df[num].describe().round(3).to_dict()
    d["categorias"] = {c: sorted(df[c].unique().tolist()) for c in cat if c != config.COLUNA_ALVO}
    return d


def gerar_figuras(df: pd.DataFrame, d: dict) -> None:
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    cor_no, cor_yes = "#7a8aa0", "#e07a2f"

    # Distribuição do alvo
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    cont = df["y"].value_counts()
    barras = ax.bar(["no", "yes"], [cont["no"], cont["yes"]], color=[cor_no, cor_yes])
    for b, v in zip(barras, [cont["no"], cont["yes"]]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / len(df):.1%})".replace(",", "."),
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, cont.max() * 1.2)
    ax.set_title("Distribuição da variável-alvo (y)")
    ax.set_ylabel("Registros")
    fig.tight_layout(); fig.savefig(config.DIR_FIGURAS / "distribuicao_alvo.png", dpi=160); plt.close(fig)

    # unknown por coluna
    unk = pd.Series({k: v["percentual"] for k, v in d["unknown"].items()}).sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.barh(unk.index, unk.values, color=cor_yes)
    for i, v in enumerate(unk.values):
        ax.text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=8)
    ax.set_xlim(0, unk.max() * 1.2)
    ax.set_title("Valores 'unknown' por coluna (%)")
    fig.tight_layout(); fig.savefig(config.DIR_FIGURAS / "unknown_por_coluna.png", dpi=160); plt.close(fig)

    # duration por classe (evidência do vazamento)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    dados = [df.loc[df.y == "no", "duration"], df.loc[df.y == "yes", "duration"]]
    bp = ax.boxplot(dados, tick_labels=["no", "yes"], showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], [cor_no, cor_yes]):
        patch.set_facecolor(c)
    ax.set_title("duration (s) por classe — só existe após a ligação")
    ax.set_ylabel("segundos")
    fig.tight_layout(); fig.savefig(config.DIR_FIGURAS / "duration_por_classe.png", dpi=160); plt.close(fig)


def main() -> None:
    df = carregar_base()
    d = diagnosticar(df)
    gerar_figuras(df, d)
    salvar_json(d, config.ARQ_DIAGNOSTICO)
    print(f"\nDiagnóstico salvo em {config.ARQ_DIAGNOSTICO.relative_to(config.RAIZ)}")
    print("Figuras em reports/figuras/")


if __name__ == "__main__":
    main()
