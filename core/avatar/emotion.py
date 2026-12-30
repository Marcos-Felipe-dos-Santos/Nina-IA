"""
core.avatar.emotion
===================
Detecção de emoções baseada puramente em palavras-chave para alta performance.
Execução em menos de 5ms — nenhuma chamada ao LLM.
"""

import string
import unicodedata
from typing import Dict, List


def _normalizar(texto: str) -> str:
    """Remove acentos, maiúsculas e pontuação."""
    decomposto = unicodedata.normalize("NFD", texto.lower())
    sem_acentos = "".join(c for c in decomposto if not unicodedata.combining(c))
    for char in string.punctuation:
        sem_acentos = sem_acentos.replace(char, " ")
    return " ".join(sem_acentos.split())


def detect_emotion(text: str, keywords_dict: Dict[str, List[str]]) -> str:
    """Detecta a emoção mais provável no texto por contagem de palavras-chave.

    Ignora maiúsculas, acentos e pontuação. Retorna a emoção com mais matches,
    ou "neutro" se nenhuma keyword for detectada.

    Args:
        text: Resposta gerada pela Nina.
        keywords_dict: Mapeamento de emoções para listas de palavras-chave.

    Returns:
        Nome da emoção ('alegria', 'tristeza', etc.) ou 'neutro'.
    """
    if not text or not keywords_dict:
        return "neutro"

    # Padding para word boundary simples
    text_padded = f" {_normalizar(text)} "

    counts: Dict[str, int] = {}
    has_matches = False

    for emotion, keywords in keywords_dict.items():
        count = 0
        for kw in keywords:
            kw_clean = _normalizar(kw)

            if not kw_clean:
                continue

            if f" {kw_clean} " in text_padded:
                count += 1
                has_matches = True

        counts[emotion] = count

    if not has_matches:
        return "neutro"

    return max(counts, key=counts.get)
