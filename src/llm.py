"""Integração com OpenRouter usando chamada de ferramentas (tool calling)."""

import json
import os
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from metrics import (
    get_average_ticket,
    get_cancellation_rate,
    get_completed_orders,
    get_monthly_revenue,
    get_total_revenue,
    get_unique_customers,
)

load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openrouter/free"

FILTER_PARAMETERS = {
    "type": "object",
    "properties": {
        "categoria": {
            "type": "string",
            "description": "Filtrar por categoria do produto (opcional).",
        },
        "canal": {
            "type": "string",
            "description": "Filtrar por canal de venda, ex: site, aplicativo, marketplace, loja física (opcional).",
        },
        "cidade": {
            "type": "string",
            "description": "Filtrar por cidade do pedido (opcional).",
        },
        "ano_mes": {
            "type": "string",
            "description": "Filtrar por mês no formato YYYY-MM, ex: 2025-07 (opcional).",
        },
    },
    "additionalProperties": False,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_total_revenue",
            "description": "Retorna a receita total (R$) considerando apenas pedidos concluídos.",
            "parameters": FILTER_PARAMETERS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_completed_orders",
            "description": "Retorna a quantidade de pedidos concluídos.",
            "parameters": FILTER_PARAMETERS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_ticket",
            "description": "Retorna o ticket médio (R$) dos pedidos concluídos.",
            "parameters": FILTER_PARAMETERS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_unique_customers",
            "description": "Retorna o número de clientes únicos com pedidos concluídos.",
            "parameters": FILTER_PARAMETERS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cancellation_rate",
            "description": "Retorna a taxa de cancelamento (%) sobre o total de pedidos.",
            "parameters": FILTER_PARAMETERS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_monthly_revenue",
            "description": "Retorna a série de receita mensal dos pedidos concluídos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": FILTER_PARAMETERS["properties"]["categoria"],
                    "canal": FILTER_PARAMETERS["properties"]["canal"],
                    "cidade": FILTER_PARAMETERS["properties"]["cidade"],
                },
                "additionalProperties": False,
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "get_total_revenue": get_total_revenue,
    "get_completed_orders": get_completed_orders,
    "get_average_ticket": get_average_ticket,
    "get_unique_customers": get_unique_customers,
    "get_cancellation_rate": get_cancellation_rate,
    "get_monthly_revenue": lambda df, **kw: get_monthly_revenue(df, **kw).to_dict(orient="records"),
}


def execute_tool(name: str, arguments: dict[str, Any], df: pd.DataFrame) -> Any:
    """Executa a ferramenta solicitada pelo modelo pelo nome."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {"erro": f"Ferramenta desconhecida: {name}"}
    clean_args = {k: v for k, v in arguments.items() if v is not None and v != ""}
    return func(df, **clean_args)


def _call_openrouter(messages: list[dict[str, Any]], api_key: str, model: str) -> dict[str, Any]:
    """Envia uma requisição para a API de chat do OpenRouter."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
    }
    response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def run_agent(question: str, df: pd.DataFrame, max_steps: int = 4) -> str:
    """Executa o loop de agente com chamada de ferramentas no OpenRouter."""
    load_dotenv(override=False)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    if not api_key or api_key == "sua_chave_openrouter_aqui":
        return (
            "Configure a variável `OPENROUTER_API_KEY` no arquivo `.env` "
            "(copie de `.env.example`) para usar o chat."
        )

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Você é um analista de dados de vendas em português do Brasil. "
                "Use sempre as ferramentas disponíveis para consultar métricas reais antes de responder. "
                "Formate valores monetários em reais (R$) e seja objetivo."
            ),
        },
        {"role": "user", "content": question},
    ]

    try:
        for _ in range(max_steps):
            data = _call_openrouter(messages, api_key, model)
            message = data["choices"][0]["message"]
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                return message.get("content") or "Não obtive resposta do modelo."

            messages.append(message)

            for call in tool_calls:
                tool_name = call["function"]["name"]
                raw_args = call["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {}

                result = execute_tool(tool_name, args, df)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": tool_name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return "O modelo atingiu o limite de chamadas de ferramentas. Tente reformular a pergunta."
    except requests.HTTPError as exc:
        return f"Erro na API do OpenRouter ({exc.response.status_code}). Modelos gratuitos podem oscilar; tente novamente."
    except Exception as exc:
        return f"Não foi possível consultar o assistente agora: {exc}"
