"""Módulo de métricas de negócio: uma função por pergunta."""

import pandas as pd


def _filter_completed(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna apenas pedidos com status concluído."""
    return df[df["status"] == "concluido"]


def _apply_optional_filters(
    df: pd.DataFrame,
    categoria: str | None = None,
    canal: str | None = None,
    cidade: str | None = None,
    ano_mes: str | None = None,
) -> pd.DataFrame:
    """Aplica filtros opcionais usados pelas ferramentas do agente."""
    filtered = df.copy()
    if categoria:
        filtered = filtered[filtered["categoria"].str.lower() == categoria.strip().lower()]
    if canal:
        filtered = filtered[filtered["canal"].str.lower() == canal.strip().lower()]
    if cidade:
        filtered = filtered[filtered["cidade"].str.lower() == cidade.strip().lower()]
    if ano_mes:
        filtered = filtered[filtered["ano_mes"] == ano_mes.strip()]
    return filtered


def get_total_revenue(
    df: pd.DataFrame,
    categoria: str | None = None,
    canal: str | None = None,
    cidade: str | None = None,
    ano_mes: str | None = None,
) -> float:
    """Calcula a receita total considerando apenas pedidos concluídos."""
    filtered = _apply_optional_filters(df, categoria, canal, cidade, ano_mes)
    completed = _filter_completed(filtered)
    return round(float(completed["receita"].sum()), 2)


def get_completed_orders(
    df: pd.DataFrame,
    categoria: str | None = None,
    canal: str | None = None,
    cidade: str | None = None,
    ano_mes: str | None = None,
) -> int:
    """Conta a quantidade de pedidos concluídos."""
    filtered = _apply_optional_filters(df, categoria, canal, cidade, ano_mes)
    completed = _filter_completed(filtered)
    return int(completed["pedido_id"].nunique())


def get_average_ticket(
    df: pd.DataFrame,
    categoria: str | None = None,
    canal: str | None = None,
    cidade: str | None = None,
    ano_mes: str | None = None,
) -> float:
    """Calcula o ticket médio dos pedidos concluídos."""
    revenue = get_total_revenue(df, categoria, canal, cidade, ano_mes)
    orders = get_completed_orders(df, categoria, canal, cidade, ano_mes)
    if orders == 0:
        return 0.0
    return round(revenue / orders, 2)


def get_unique_customers(
    df: pd.DataFrame,
    categoria: str | None = None,
    canal: str | None = None,
    cidade: str | None = None,
    ano_mes: str | None = None,
) -> int:
    """Conta clientes únicos com pedidos concluídos."""
    filtered = _apply_optional_filters(df, categoria, canal, cidade, ano_mes)
    completed = _filter_completed(filtered)
    return int(completed["cliente_id"].nunique())


def get_cancellation_rate(
    df: pd.DataFrame,
    categoria: str | None = None,
    canal: str | None = None,
    cidade: str | None = None,
    ano_mes: str | None = None,
) -> float:
    """Calcula a taxa de cancelamento (%) sobre o total de pedidos."""
    filtered = _apply_optional_filters(df, categoria, canal, cidade, ano_mes)
    total = int(filtered["pedido_id"].nunique())
    if total == 0:
        return 0.0
    canceled = int(filtered[filtered["status"] == "cancelado"]["pedido_id"].nunique())
    return round((canceled / total) * 100, 2)


def get_monthly_revenue(
    df: pd.DataFrame,
    categoria: str | None = None,
    canal: str | None = None,
    cidade: str | None = None,
) -> pd.DataFrame:
    """Retorna a receita mensal dos pedidos concluídos."""
    filtered = _apply_optional_filters(df, categoria, canal, cidade)
    completed = _filter_completed(filtered)
    if completed.empty:
        return pd.DataFrame(columns=["ano_mes", "receita"])
    monthly = (
        completed.groupby("ano_mes", as_index=False)["receita"]
        .sum()
        .sort_values("ano_mes")
    )
    monthly["receita"] = monthly["receita"].round(2)
    return monthly
