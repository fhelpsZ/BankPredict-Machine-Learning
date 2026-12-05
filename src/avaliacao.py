"""Métricas e gráficos de avaliação.

Por que não só acurácia? Com 11,27% de 'yes', um modelo que sempre responde 'no'
acerta 88,73% e não encontra NENHUM cliente interessado. Por isso olhamos
Precision, Recall, F1, ROC-AUC e PR-AUC (Average Precision), além da matriz de
confusão.

Uso (depois de rodar os experimentos):  python -m src.avaliacao
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src import config

COR_PRINCIPAL = "#e07a2f"
COR_BASELINE = "#7a8aa0"


def calcular_metricas(y_true, proba, limiar: float = config.LIMIAR_DECISAO) -> dict:
    """Métricas no conjunto de teste. `proba` = probabilidade da classe 'yes'."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def metricas_sempre_no(y_true) -> dict:
    """Referência: classificador que sempre prevê 'no' (prova da armadilha da acurácia)."""
    y_true = np.asarray(y_true)
    pred = np.zeros_like(y_true)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, pred), "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _rotulo(linha) -> str:
    return f"Exp {int(linha['experimento'])}"


def grafico_comparacao(res: pd.DataFrame) -> None:
    """Barras agrupadas: F1, Recall e PR-AUC por experimento."""
    metricas = [("f1", "F1-score"), ("recall", "Recall"), ("pr_auc", "PR-AUC")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    rotulos = [_rotulo(r) for _, r in res.iterrows()]
    for ax, (col, titulo) in zip(axes, metricas):
        cores = [COR_PRINCIPAL if t == "dados" else COR_BASELINE for t in res["tipo_alteracao"]]
        barras = ax.bar(rotulos, res[col], color=cores)
        for b, v in zip(barras, res[col]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(titulo)
        ax.set_ylim(0, max(res[col].max() * 1.18, 0.1))
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Comparação no MESMO conjunto de teste  (laranja = dados modificados; cinza = só o algoritmo)", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "comparacao_metricas.png", dpi=160)
    plt.close(fig)


def grafico_matrizes(res: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4))
    for ax, (_, r) in zip(axes.ravel(), res.iterrows()):
        m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(m, cmap="Oranges")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:,}".replace(",", "."), ha="center", va="center",
                        color="white" if m[i, j] > m.max() * 0.55 else "black", fontsize=11)
        ax.set_xticks([0, 1], ["prev. no", "prev. yes"])
        ax.set_yticks([0, 1], ["real no", "real yes"])
        ax.set_title(f"Exp {int(r['experimento'])} — {r['algoritmo']}", fontsize=9)
    fig.suptitle("Matrizes de confusão (conjunto de teste)")
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "matrizes_confusao.png", dpi=160)
    plt.close(fig)


def grafico_curvas(res: pd.DataFrame, probas: pd.DataFrame) -> None:
    y = probas["y_true"].values
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for _, r in res.iterrows():
        col = f"exp{int(r['experimento'])}"
        fpr, tpr, _ = roc_curve(y, probas[col])
        pre, rec, _ = precision_recall_curve(y, probas[col])
        a1.plot(fpr, tpr, label=f"Exp {int(r['experimento'])} (AUC={r['roc_auc']:.3f})")
        a2.plot(rec, pre, label=f"Exp {int(r['experimento'])} (AP={r['pr_auc']:.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="Taxa de falsos positivos", ylabel="Recall", title="Curva ROC")
    a2.axhline(y.mean(), color="k", ls="--", lw=0.8, label=f"Acaso ({y.mean():.3f})")
    a2.set(xlabel="Recall", ylabel="Precision", title="Curva Precision–Recall")
    a1.legend(fontsize=7); a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "curvas_roc_pr.png", dpi=160)
    plt.close(fig)


def main() -> None:
    if not config.ARQ_RESULTADOS.exists():
        raise SystemExit("Rode antes: python -m src.experimentos")
    res = pd.read_csv(config.ARQ_RESULTADOS)
    probas = pd.read_csv(config.ARQ_PROBAS_TESTE, index_col=0)
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    grafico_comparacao(res)
    grafico_matrizes(res)
    grafico_curvas(res, probas)
    print("Figuras geradas em reports/figuras/: comparacao_metricas, matrizes_confusao, curvas_roc_pr")


if __name__ == "__main__":
    main()
