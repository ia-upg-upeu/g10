"""Carga el corpus normativo curado (Norma CE.010 + Manual MCV MTC + Protocolo Baches Perú)."""
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Any

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "normativa" / "normativa_vial_peru.json"

def load_default_corpus() -> List[Dict[str, Any]]:
    with open(DEFAULT_CORPUS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
