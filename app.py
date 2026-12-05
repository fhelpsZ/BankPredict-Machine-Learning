"""BankPredict — aplicação Streamlit.

Este arquivo SÓ usa o modelo já treinado (models/modelo_final.joblib).
Nada de treino aqui: o desenvolvimento do modelo fica em src/.

Executar (na raiz do projeto):  streamlit run app.py
"""
import streamlit as st

from src import config
from src.predicao import carregar_modelo, prever, validar_entrada
from src.registro import RegistroPredicaoErro, registrar_predicao

st.set_page_config(page_title="BankPredict", page_icon="🏦", layout="wide")

# Rótulos em português + ajuda. Os DOMÍNIOS (categorias, faixas) vêm do modelo salvo.
ROTULOS = {
    "age": ("Idade", "Idade do cliente, em anos."),
    "job": ("Profissão", "Tipo de ocupação."),
    "marital": ("Estado civil", None),
    "education": ("Escolaridade", None),
    "default": ("Possui crédito em inadimplência?", "'unknown' = informação não disponível."),
    "housing": ("Possui financiamento imobiliário?", None),
    "loan": ("Possui empréstimo pessoal?", None),
    "contact": ("Meio de contato", None),
    "month": ("Mês do contato", None),
    "day_of_week": ("Dia da semana do contato", None),
    "campaign": ("Contatos nesta campanha", "Nº de contatos com este cliente NESTA campanha (inclui o próximo)."),
    "previous": ("Contatos em campanhas anteriores", "Quantas vezes o cliente foi contatado ANTES desta campanha."),
    "poutcome": ("Resultado da campanha anterior", None),
    "emp.var.rate": ("Taxa de variação do emprego", "Indicador trimestral."),
    "cons.price.idx": ("Índice de preços ao consumidor", "Indicador mensal."),
    "cons.conf.idx": ("Índice de confiança do consumidor", "Indicador mensal."),
    "euribor3m": ("Taxa Euribor 3 meses", "Indicador diário."),
    "nr.employed": ("Nº de funcionários (milhares)", "Indicador trimestral."),
}
ORDEM_MESES = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
ORDEM_DIAS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


@st.cache_resource(show_spinner="Carregando o modelo salvo...")
def _carregar():
    return carregar_modelo()


def _ordenar(opcoes, ordem):
    """Ordena categorias de forma natural SEM inventar nenhuma (só as existentes)."""
    return [o for o in ordem if o in opcoes] + [o for o in opcoes if o not in ordem]


def _campo_numerico(nome, spec, chave=None):
    rotulo, ajuda = ROTULOS.get(nome, (nome, None))
    if spec["inteiro"]:
        return st.number_input(rotulo, min_value=int(spec["min"]), max_value=int(spec["max"]),
                               value=int(spec["mediana"]), step=1, help=ajuda, key=chave or nome)
    return st.number_input(rotulo, min_value=float(spec["min"]), max_value=float(spec["max"]),
                           value=float(spec["mediana"]), step=0.1, format="%.3f", help=ajuda, key=chave or nome)


def _campo_categorico(nome, spec):
    rotulo, ajuda = ROTULOS.get(nome, (nome, None))
    opcoes = spec["opcoes"]
    if nome == "month":
        opcoes = _ordenar(opcoes, ORDEM_MESES)
    elif nome == "day_of_week":
        opcoes = _ordenar(opcoes, ORDEM_DIAS)
    padrao = opcoes.index(spec["moda"]) if spec.get("moda") in opcoes else 0
    return st.selectbox(rotulo, opcoes, index=padrao, help=ajuda, key=nome)


try:
    pipeline, meta = _carregar()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

campos = meta["campos"]
colunas = meta["colunas_entrada"]

# ----------------------------------------------------------------------------
# Cabeçalho
# ----------------------------------------------------------------------------
st.title("🏦 BankPredict")
st.markdown(
    "Estimativa da **chance de um cliente aderir a uma oferta de depósito a prazo**, "
    "com base em padrões históricos da campanha de marketing de um banco (base *Bank Marketing*, UCI). "
    "Informe os dados do cliente **antes do contato** e clique em *Prever*."
)

with st.sidebar:
    st.subheader("Modelo em uso")
    st.write(f"**Experimento:** {meta['experimento_id']}")
    st.write(f"**Algoritmo:** {meta['algoritmo']}")
    st.write(f"**Versão:** `{meta['versao_modelo']}`")
    st.caption(meta["alteracao"])
    m = meta["metricas_teste"]
    st.markdown("**Desempenho no conjunto de teste**")
    st.write(f"Recall: {m['recall']:.3f}  \nPrecision: {m['precision']:.3f}  \n"
             f"F1: {m['f1']:.3f}  \nPR-AUC: {m['pr_auc']:.3f}")
    st.caption("A variável `duration` (duração da ligação) não é usada: só é conhecida depois do contato.")

# ----------------------------------------------------------------------------
# Histórico com campanhas anteriores
# O checkbox fica FORA do st.form de propósito: dentro de um form o Streamlit só
# reexecuta o script no envio, e os campos dependentes não apareceriam a tempo.
# ----------------------------------------------------------------------------
st.subheader("Histórico com campanhas anteriores")
ja_contatado = st.checkbox("Cliente já foi contatado em campanha anterior?", value=False, key="ja_contatado",
                           help="Se desmarcado, o cliente nunca foi contatado (pdays = 999 nos dados).")

# ----------------------------------------------------------------------------
# Formulário
# ----------------------------------------------------------------------------
with st.form("formulario_cliente"):
    st.subheader("Perfil do cliente")
    c1, c2, c3, c4 = st.columns(4)
    with c1: entrada_idade = _campo_numerico("age", campos["age"])
    with c2: entrada_job = _campo_categorico("job", campos["job"])
    with c3: entrada_marital = _campo_categorico("marital", campos["marital"])
    with c4: entrada_edu = _campo_categorico("education", campos["education"])

    st.subheader("Situação financeira")
    c1, c2, c3 = st.columns(3)
    with c1: entrada_default = _campo_categorico("default", campos["default"])
    with c2: entrada_housing = _campo_categorico("housing", campos["housing"])
    with c3: entrada_loan = _campo_categorico("loan", campos["loan"])

    st.subheader("Contato da campanha")
    c1, c2, c3, c4 = st.columns(4)
    with c1: entrada_contact = _campo_categorico("contact", campos["contact"])
    with c2: entrada_month = _campo_categorico("month", campos["month"])
    with c3: entrada_dia = _campo_categorico("day_of_week", campos["day_of_week"])
    with c4: entrada_campaign = _campo_numerico("campaign", campos["campaign"])

    if ja_contatado:
        st.subheader("Detalhes do contato anterior")
        c1, c2, c3 = st.columns(3)
        with c1:
            dias = st.number_input("Dias desde o último contato", min_value=int(campos["pdays"]["min"]),
                                   max_value=int(campos["pdays"]["max"]), value=int(campos["pdays"]["mediana"]),
                                   step=1, key="dias_ultimo_contato")
        with c2:
            previous = st.number_input("Contatos em campanhas anteriores", min_value=1,
                                       max_value=int(campos["previous"]["max"]), value=1, step=1,
                                       key="previous", help=ROTULOS["previous"][1])
        with c3:
            opcoes_pout = [o for o in campos["poutcome"]["opcoes"] if o != "nonexistent"]
            poutcome = st.selectbox("Resultado da campanha anterior", opcoes_pout, key="poutcome")
    else:
        st.caption("Cliente nunca contatado antes: o modelo recebe pdays = 999, previous = 0 e "
                   "poutcome = nonexistent (convenção da base).")

    st.subheader("Contexto econômico")
    st.caption("Indicadores de um mesmo período. Os valores iniciais são as medianas observadas no treino.")
    macro = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
    macro = [m for m in macro if m in campos]   # (o Exp. 4 removeria nr.employed; o app respeita o que o modelo usa)
    entradas_macro = {}
    for i, nome in enumerate(macro):
        if i % 3 == 0:                          # 3 por linha: rótulos longos cabem sem quebrar e alinham
            cols = st.columns(3)
        with cols[i % 3]:
            entradas_macro[nome] = _campo_numerico(nome, campos[nome])

    enviado = st.form_submit_button("🔮 Prever", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------
# Previsão
# ----------------------------------------------------------------------------
if enviado:
    entrada = {
        "age": int(entrada_idade), "job": entrada_job, "marital": entrada_marital,
        "education": entrada_edu, "default": entrada_default, "housing": entrada_housing,
        "loan": entrada_loan, "contact": entrada_contact, "month": entrada_month,
        "day_of_week": entrada_dia, "campaign": int(entrada_campaign),
        "pdays": int(dias) if ja_contatado else config.VALOR_PDAYS_SEM_CONTATO,
        "previous": int(previous) if ja_contatado else 0,
        "poutcome": poutcome if ja_contatado else "nonexistent",
        **entradas_macro,
    }
    entrada = {c: entrada[c] for c in colunas}  # só o que o modelo realmente usa
    try:
        validar_entrada(entrada, campos)
    except ValueError as e:
        st.error("Dados inválidos:\n\n" + str(e))
        st.stop()

    classe, proba = prever(pipeline, entrada, colunas)

    st.divider()
    esq, dir_ = st.columns([2, 1])
    with esq:
        if classe == "yes":
            st.success("### ✅ Tende a ADERIR à oferta")
        else:
            st.warning("### ⚪ Tende a NÃO aderir à oferta")
        st.progress(min(max(proba, 0.0), 1.0), text=f"Probabilidade estimada de adesão: {proba:.1%}")
        st.caption(
            f"Classe prevista usando o limiar {meta['limiar_decisao']:.0%} sobre a probabilidade do modelo. "
            "É uma **estimativa baseada em dados históricos**, não uma garantia sobre o comportamento do cliente. "
            "A probabilidade **não é calibrada**: o modelo foi treinado com a classe 'yes' balanceada "
            "(oversampling), o que a infla em relação à frequência real de adesão (11,3% na base). "
            "Use-a para classificar e ordenar clientes, não como chance real."
        )
    with dir_:
        st.metric("Probabilidade de 'yes'", f"{proba:.1%}")
        st.caption(f"Modelo: experimento {meta['experimento_id']} · `{meta['versao_modelo']}`")

    # Registro obrigatório: se falhar, o usuário PRECISA ver o erro.
    try:
        reg = registrar_predicao(entrada, classe, proba, meta["experimento_id"], meta["versao_modelo"])
        st.info(f"Previsão registrada em `logs/predicoes.csv` ({reg['data_hora']}, horário de Fortaleza).")
    except RegistroPredicaoErro as e:
        st.error(f"⚠️ A previsão foi calculada, mas NÃO foi registrada: {e}")
        raise
