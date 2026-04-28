"""
Chargement du dataset brut.
Point d'entrée unique pour lire le CSV — centralise le chemin DATA_RAW.
"""

from pathlib import Path

import pandas as pd


def load_raw(csv_path: str | Path | None = None) -> pd.DataFrame:
    """
    Charge le dataset depuis DATA_RAW (config.py) ou un chemin fourni.

    Parameters
    ----------
    csv_path : chemin optionnel vers un CSV alternatif (tests, staging…)

    Returns
    -------
    pd.DataFrame brut (aucune transformation appliquée)
    """
    if csv_path is None:
        from src.config import DATA_RAW
        csv_path = DATA_RAW
    return pd.read_csv(csv_path)
