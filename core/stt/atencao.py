"""
core.stt.atencao
================
Decide, pelo texto, se a fala é com a Nina, se é uma interrupção ou se é só a
voz dela mesma voltando pelas caixas de som.
"""

import re
import unicodedata
from difflib import SequenceMatcher
from typing import List

# "Mina" só vale como chamado: é como o Whisper às vezes entende "Nina"
_NOME = re.compile(r"\bo?nin+h?a\b|^(?:(?:o|oi|ei|hey|e ai) )?mina\b")
_CHAMADO = re.compile(r"^(?:(?:o|oi|ei|hey|e ai|ola) )?(?:o?nin+h?a|mina)$")

_PARAR = {"para", "pare", "parar", "parou", "chega", "quieta", "silencio", "calada", "cala", "boca"}
_ESPERAR = {"espera", "pera", "perai", "calma", "nao"}
# Quem escuta diz estas sem querer interromper
_ACOMPANHA = {
    "aham", "uhum", "uh", "huh", "hum", "hm", "ah", "oh", "e", "eh", "sim", "ta", "ok", "certo", "isso",
    "legal", "entendi", "nossa", "verdade", "serio", "ha", "haha", "kkk", "obrigado", "obrigada", "bom",
}


def palavras(texto: str) -> List[str]:
    """Palavras em minúsculas, sem acentos nem pontuação."""
    sem_acento = unicodedata.normalize("NFKD", texto.lower())
    limpo = "".join(c for c in sem_acento if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", limpo).split()


def chamou(texto: str) -> bool:
    """Informa se o nome da Nina aparece na fala."""
    return bool(_NOME.search(" ".join(palavras(texto))))


def so_chamou(texto: str) -> bool:
    """Informa se a fala é só o nome, à espera de atenção."""
    return bool(_CHAMADO.match(" ".join(palavras(texto))))


def _iguais(a: str, b: str) -> bool:
    return a == b or (len(a) > 3 and SequenceMatcher(None, a, b).ratio() >= 0.75)


def sem_eco(texto: str, dito: str) -> List[str]:
    """Palavras da fala que não vieram do que a Nina está dizendo.

    Uma palavra só é eco se a vizinha também for: ela dizer "para ser sincera"
    não impede que "para, para" a interrompa.
    """
    lista, dela = palavras(texto), palavras(dito)
    if len(lista) == 1:
        return [p for p in lista if p in _PARAR or not any(_iguais(p, d) for d in dela)]
    eco = set()
    for i in range(len(lista) - 1):
        if any(_iguais(lista[i], a) and _iguais(lista[i + 1], b) for a, b in zip(dela, dela[1:])):
            eco |= {i, i + 1}
    return [p for i, p in enumerate(lista) if i not in eco]


def e_eco(texto: str, dito: str) -> bool:
    """Informa se a fala é a voz da Nina, mesmo com palavras mal entendidas."""
    return len(sem_eco(texto, dito)) * 2 < max(1, len(palavras(texto)))


def interrompe(texto: str, dito: str, so_com_nome: bool = False) -> bool:
    """Informa se a fala deve calar a Nina."""
    if chamou(texto) and not chamou(dito):
        return True
    if so_com_nome or e_eco(texto, dito):
        return False
    novas = sem_eco(texto, dito)
    if any(p in _PARAR or p in _ESPERAR for p in novas):
        return True
    return len([p for p in novas if p not in _ACOMPANHA]) >= 2


def so_mandou_parar(texto: str) -> bool:
    """Informa se o pedido é só para ficar quieta, sem nada a responder."""
    lista = palavras(texto)
    resto = [p for p in lista if p not in _PARAR | _ACOMPANHA | {"nina", "mina", "a", "por", "favor", "de", "falar"}]
    return not resto and any(p in _PARAR for p in lista)
