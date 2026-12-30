"""Painel interativo de vendas com Streamlit, Plotly e assistente OpenRouter."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Garante que os módulos em src/ sejam encontrados ao rodar `streamlit run src/app.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm import run_agent
from metrics import (
    get_average_ticket,
    get_cancellation_rate,
    get_completed_orders,
    get_monthly_revenue,
    get_total_revenue,
    get_unique_customers,
)
from preprocess import CLEAN_DATA_PATH, load_clean_data, run_etl


def format_brl(value: float) -> str:
    """Formata um número float para moeda brasileira (R$)."""
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


@st.cache_data
def get_data() -> pd.DataFrame:
    """Carrega os dados limpos; se o arquivo ainda não existir, executa o ETL."""
    if not CLEAN_DATA_PATH.exists():
        run_etl()
    return load_clean_data(CLEAN_DATA_PATH)


def main() -> None:
    st.set_page_config(page_title="Painel de Vendas IA", page_icon="📊", layout="wide")
    st.title("Painel de Vendas com IA")
    st.caption("Acompanhe indicadores de pedidos concluídos e faça perguntas ao assistente.")

    df = get_data()

    # Filtros na barra lateral
    st.sidebar.header("Filtros")
    categorias = ["Todas"] + sorted(df["categoria"].dropna().unique().tolist())
    canais = ["Todos"] + sorted(df["canal"].dropna().unique().tolist())
    cidades = ["Todas"] + sorted(df["cidade"].dropna().unique().tolist())

    cat_sel = st.sidebar.selectbox("Categoria", categorias)
    canal_sel = st.sidebar.selectbox("Canal de venda", canais)
    cidade_sel = st.sidebar.selectbox("Cidade", cidades)

    filtered = df.copy()
    if cat_sel != "Todas":
        filtered = filtered[filtered["categoria"] == cat_sel]
    if canal_sel != "Todos":
        filtered = filtered[filtered["canal"] == canal_sel]
    if cidade_sel != "Todas":
        filtered = filtered[filtered["cidade"] == cidade_sel]

    # Cards de métricas
    receita = get_total_revenue(filtered)
    pedidos = get_completed_orders(filtered)
    ticket_medio = get_average_ticket(filtered)
    clientes = get_unique_customers(filtered)
    taxa_cancel = get_cancellation_rate(filtered)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Receita Total", format_brl(receita))
    col2.metric("Pedidos Concluídos", f"{pedidos}")
    col3.metric("Ticket Médio", format_brl(ticket_medio))
    col4.metric("Clientes Únicos", f"{clientes}")
    col5.metric("Taxa de Cancelamento", f"{taxa_cancel:.1f}%")

    # Gráfico de receita mensal (Plotly)
    st.subheader("Receita Mensal (Pedidos Concluídos)")
    monthly = get_monthly_revenue(filtered)
    if monthly.empty:
        st.info("Nenhum pedido concluído encontrado para os filtros selecionados.")
    else:
        fig = px.bar(
            monthly,
            x="ano_mes",
            y="receita",
            labels={"ano_mes": "Mês", "receita": "Receita (R$)"},
            text_auto=".2s",
            color_discrete_sequence=["#2563EB"],
        )
        fig.update_layout(xaxis_title="Mês", yaxis_title="Receita (R$)", margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)

    # Chat com o assistente (tool calling)
    st.divider()
    st.subheader("Assistente de Dados")
    st.caption("Pergunte sobre receita, pedidos, ticket médio, clientes únicos ou cancelamentos.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ex: Qual foi a receita total no canal site?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando métricas..."):
                answer = run_agent(prompt, filtered)
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
