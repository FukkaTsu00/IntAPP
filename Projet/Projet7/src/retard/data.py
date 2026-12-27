"""Chargement, jointures et construction de la cible `retard` (Olist)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config

ORDERS_DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def _path(data_dir: str | Path, filename: str) -> Path:
    return Path(data_dir) / filename


def load_orders(
    data_dir: str | Path = config.DATA_DIR,
    *,
    include_outcome_time: bool = False,
) -> pd.DataFrame:
    """Commandes livrées avec les dates nécessaires et la cible `retard`.

    Seules les commandes `delivered` ayant une date d'achat, une date de
    livraison réelle et une date estimée sont conservées. La date de livraison
    réelle et la date de remise au transporteur ne sont pas retournées par
    défaut : elles servent uniquement à construire la cible puis sont écartées
    (anti-fuite). Avec `include_outcome_time=True`, seul un horodatage de
    disponibilité de l'issue (`outcome_available_ts`) est ajouté pour calculer
    l'historique vendeur de façon causale ; il n'entre jamais dans X.

    Cet horodatage est celui auquel l'issue est réellement observable :
    - commande à l'heure : à sa livraison effective (avant la date estimée) ;
    - commande en retard : dès le lendemain de la date estimée, puisque
      l'absence de livraison à la fin du jour promis suffit à connaître le
      retard (la livraison réelle peut survenir bien plus tard).
    """
    orders = pd.read_csv(
        _path(data_dir, config.ORDERS_FILE),
        parse_dates=ORDERS_DATE_COLUMNS,
    )
    orders = orders.loc[orders["order_status"] == "delivered"].copy()
    orders = orders.dropna(
        subset=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    )

    delivered_day = orders["order_delivered_customer_date"].dt.normalize()
    estimated_day = orders["order_estimated_delivery_date"].dt.normalize()
    orders[config.TARGET] = (delivered_day > estimated_day).astype(int)

    keep = [
        "order_id",
        "customer_id",
        "order_purchase_timestamp",
        "order_estimated_delivery_date",
        config.TARGET,
    ]
    if include_outcome_time:
        known_after_estimate = estimated_day + pd.Timedelta(days=1)
        orders["outcome_available_ts"] = orders[
            "order_delivered_customer_date"
        ].where(orders[config.TARGET] == 0, known_after_estimate)
        keep.append("outcome_available_ts")
    return orders[keep].reset_index(drop=True)


def load_item_features(data_dir: str | Path = config.DATA_DIR) -> pd.DataFrame:
    """Agrège les articles par commande et enrichit avec le produit.

    Une commande Olist peut contenir plusieurs articles (et parfois plusieurs
    vendeurs). Contrat d'une ligne par commande :
    - `price`, `freight_value`, `weight_g`, `volume_cm3` : sommes sur les articles ;
    - `seller_id`, `product_id`, `category` : premier article (plus petit
      `order_item_id`), choix déterministe documenté comme limite.
    """
    items = pd.read_csv(_path(data_dir, config.ITEMS_FILE))
    products = pd.read_csv(_path(data_dir, config.PRODUCTS_FILE))

    translation_path = _path(data_dir, config.CATEGORY_TRANSLATION_FILE)
    if translation_path.exists():
        translation = pd.read_csv(translation_path)
        products = products.merge(
            translation, on="product_category_name", how="left"
        )
        products["category"] = (
            products["product_category_name_english"]
            .fillna(products["product_category_name"])
            .fillna("autre")
        )
    else:
        products["category"] = products["product_category_name"].fillna("autre")

    products["volume_cm3"] = (
        products["product_length_cm"]
        * products["product_height_cm"]
        * products["product_width_cm"]
    )

    product_cols = [
        "product_id",
        "category",
        "product_weight_g",
        "volume_cm3",
    ]
    merged = items.merge(products[product_cols], on="product_id", how="left")
    merged = merged.sort_values(["order_id", "order_item_id"], kind="mergesort")

    first_item = (
        merged.drop_duplicates("order_id", keep="first")
        .set_index("order_id")[["seller_id", "product_id", "category"]]
    )
    aggregated = merged.groupby("order_id", sort=False).agg(
        price=("price", "sum"),
        freight_value=("freight_value", "sum"),
        weight_g=("product_weight_g", "sum"),
        volume_cm3=("volume_cm3", "sum"),
    )

    out = first_item.join(aggregated).reset_index()
    out["category"] = out["category"].fillna("autre").astype(str).str.strip()
    out.loc[out["category"] == "", "category"] = "autre"
    return out


def load_customers(data_dir: str | Path = config.DATA_DIR) -> pd.DataFrame:
    customers = pd.read_csv(
        _path(data_dir, config.CUSTOMERS_FILE),
        usecols=["customer_id", "customer_zip_code_prefix", "customer_state"],
    )
    return customers


def load_sellers(data_dir: str | Path = config.DATA_DIR) -> pd.DataFrame:
    sellers = pd.read_csv(
        _path(data_dir, config.SELLERS_FILE),
        usecols=["seller_id", "seller_zip_code_prefix", "seller_state"],
    )
    return sellers


def build_orders_dataset(
    data_dir: str | Path = config.DATA_DIR,
    *,
    include_outcome_time: bool = False,
) -> pd.DataFrame:
    """Jointure complète : commandes livrées + articles + clients + vendeurs.

    Retourne une ligne par commande livrée avec les colonnes brutes utiles au
    calcul des variables autorisées. Aucune colonne de paiement ou d'avis n'est
    chargée.
    """
    orders = load_orders(data_dir, include_outcome_time=include_outcome_time)
    items = load_item_features(data_dir)
    customers = load_customers(data_dir)
    sellers = load_sellers(data_dir)

    dataset = (
        orders.merge(items, on="order_id", how="inner")
        .merge(customers, on="customer_id", how="left")
        .merge(sellers, on="seller_id", how="left")
    )
    return dataset.reset_index(drop=True)


def temporal_split(
    df: pd.DataFrame,
    train_fraction: float = config.TRAIN_FRACTION,
    ts_col: str = "purchase_ts",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpe chronologique : les plus anciennes en train, les plus récentes en test."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction doit être strictement entre 0 et 1.")
    ordered = df.sort_values(ts_col, kind="mergesort").reset_index(drop=True)
    cutoff = int(len(ordered) * train_fraction)
    cutoff = min(max(cutoff, 1), len(ordered) - 1)
    train = ordered.iloc[:cutoff].copy()
    test = ordered.iloc[cutoff:].copy()
    return train, test


def filter_outcomes_known_before(
    df: pd.DataFrame,
    cutoff,
    estimated_col: str = "order_estimated_delivery_date",
) -> pd.DataFrame:
    """Garde les lignes dont la date estimée précède le jour du cutoff.

    Le filtre repose uniquement sur la date de livraison estimée, connue dès
    l'achat : une commande dont le jour promis est écoulé a une issue connue au
    cutoff, qu'elle ait été livrée à l'heure ou qu'elle soit encore en transit
    (donc déjà en retard). Il ne dépend jamais de la date de livraison réelle
    ni de l'issue, ce qui évite d'écarter disproportionnellement les retards
    livrés tardivement.

    Utilisé pour que le modèle d'évaluation n'apprenne qu'avec des labels déjà
    observables au début de la période sur laquelle il est évalué.
    """
    if estimated_col not in df.columns:
        raise ValueError(
            f"Colonne {estimated_col!r} absente : impossible de vérifier la "
            "disponibilité des labels par date estimée."
        )
    cutoff_day = pd.Timestamp(cutoff).normalize()
    estimated_days = pd.to_datetime(
        df[estimated_col], errors="coerce"
    ).dt.normalize()
    mask = estimated_days.notna() & (estimated_days < cutoff_day)
    return df.loc[mask].reset_index(drop=True)
