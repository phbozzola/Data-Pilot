"""Módulo de ETL: extração, limpeza e carga dos dados de vendas."""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "sales.csv"
CLEAN_DATA_PATH = BASE_DIR / "data_processed" / "sales_clean.csv"


def normalize_status(value: str) -> str:
    """Padroniza o status do pedido para minúsculo sem espaços/acentos comuns."""
    if pd.isna(value):
        return "desconhecido"
    text = str(value).strip().lower()
    mapping = {
        "concluído": "concluido",
        "concluido": "concluido",
        "cancelado": "cancelado",
        "pendente": "pendente",
    }
    return mapping.get(text, text)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carrega o CSV bruto de vendas."""
    return pd.read_csv(path)


def transform_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica regras de limpeza e cria colunas derivadas."""
    clean = df.copy()

    # Remover espaços extras em colunas de texto
    text_cols = clean.select_dtypes(include="object").columns
    for col in text_cols:
        clean[col] = clean[col].astype(str).str.strip()

    # Converter datas
    clean["data"] = pd.to_datetime(clean["data"], errors="coerce")

    # Padronizar status
    clean["status"] = clean["status"].apply(normalize_status)

    # Garantir tipos numéricos
    clean["quantidade"] = pd.to_numeric(clean["quantidade"], errors="coerce").fillna(0).astype(int)
    clean["preco_unitario"] = pd.to_numeric(clean["preco_unitario"], errors="coerce").fillna(0.0)

    # Remover duplicados (por pedido_id e linha completa)
    clean = clean.drop_duplicates()
    if "pedido_id" in clean.columns:
        clean = clean.drop_duplicates(subset=["pedido_id"], keep="first")

    # Remover linhas sem data válida
    clean = clean.dropna(subset=["data"])

    # Criar coluna de receita
    clean["receita"] = (clean["quantidade"] * clean["preco_unitario"]).round(2)

    # Coluna auxiliar de ano-mês para gráficos e agrupamentos
    clean["ano_mes"] = clean["data"].dt.to_period("M").astype(str)

    # Ordenar por data
    clean = clean.sort_values("data").reset_index(drop=True)
    return clean


def save_clean_data(df: pd.DataFrame, path: Path = CLEAN_DATA_PATH) -> Path:
    """Salva o DataFrame limpo com ';' como separador e ',' como decimal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        sep=";",
        decimal=",",
        date_format="%Y-%m-%d",
        encoding="utf-8",
    )
    return path


def load_clean_data(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Lê o CSV limpo usando ';' como separador e ',' como decimal."""
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8")
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    return df


def run_etl() -> pd.DataFrame:
    """Executa o pipeline completo de ETL."""
    raw = load_raw_data()
    clean = transform_sales(raw)
    saved_path = save_clean_data(clean)
    print(f"ETL concluído: {len(raw)} linhas lidas -> {len(clean)} linhas salvas em {saved_path}")
    return clean


if __name__ == "__main__":
    run_etl()
