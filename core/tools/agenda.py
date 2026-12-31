"""
core.tools.agenda
=================
Lembretes que a Nina fala em voz alta na hora marcada. Ficam em
data/agenda.json; os que vencerem com ela fechada são avisados ao abrir.
"""

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ARQUIVO = Path(__file__).resolve().parents[2] / "data" / "agenda.json"
_PASSOS = {"diario": timedelta(days=1), "semanal": timedelta(weeks=1)}


class Agenda:
    """Lista de lembretes gravada em disco."""

    def __init__(self, arquivo: Path = ARQUIVO) -> None:
        self._arquivo = Path(arquivo)
        self._trava = threading.RLock()
        self._itens: List[Dict[str, Any]] = []
        if self._arquivo.exists():
            try:
                self._itens = json.loads(self._arquivo.read_text(encoding="utf-8"))
            except ValueError as erro:
                copia = self._arquivo.with_suffix(".danificado.json")
                os.replace(self._arquivo, copia)
                logger.error("agenda.json estava danificado; guardado em %s (%s)", copia, erro)

    def _gravar(self) -> None:
        self._itens.sort(key=lambda i: i["quando"])
        self._arquivo.parent.mkdir(parents=True, exist_ok=True)
        parcial = self._arquivo.with_suffix(".tmp")
        with open(parcial, "w", encoding="utf-8") as arquivo:
            json.dump(self._itens, arquivo, ensure_ascii=False, indent=2)
            arquivo.flush()
            os.fsync(arquivo.fileno())
        os.replace(parcial, self._arquivo)

    def agendar(self, texto: str, quando: datetime, repetir: str = "nunca") -> Dict[str, Any]:
        """Guarda um lembrete."""
        item = {
            "id": uuid.uuid4().hex[:6],
            "texto": texto.strip(),
            "quando": quando.isoformat(timespec="seconds"),
            "repetir": repetir,
        }
        with self._trava:
            self._itens.append(item)
            self._gravar()
        return item

    def listar(self) -> List[Dict[str, Any]]:
        """Lembretes em ordem de data."""
        with self._trava:
            return [dict(i) for i in self._itens]

    def cancelar(self, id_: str) -> Optional[Dict[str, Any]]:
        """Remove um lembrete e o devolve."""
        with self._trava:
            for item in self._itens:
                if item["id"] == id_:
                    self._itens.remove(item)
                    self._gravar()
                    return item
        return None

    def tem_vencido(self, agora: Optional[datetime] = None) -> bool:
        """Informa se há lembrete na hora de avisar."""
        limite = agora or datetime.now()
        with self._trava:
            return any(datetime.fromisoformat(i["quando"]) <= limite for i in self._itens)

    def retirar_vencidos(self, agora: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Devolve os vencidos e remarca os que se repetem."""
        limite = agora or datetime.now()
        with self._trava:
            vencidos = [i for i in self._itens if datetime.fromisoformat(i["quando"]) <= limite]
            for item in vencidos:
                self._itens.remove(item)
                if passo := _PASSOS.get(item["repetir"]):
                    proximo = datetime.fromisoformat(item["quando"])
                    while proximo <= limite:
                        proximo += passo
                    self._itens.append({**item, "quando": proximo.isoformat(timespec="seconds")})
            if vencidos:
                self._gravar()
            return [dict(i) for i in vencidos]


def frase_de_aviso(item: Dict[str, Any], agora: Optional[datetime] = None) -> str:
    """O que a Nina fala quando o lembrete vence."""
    quando = datetime.fromisoformat(item["quando"])
    if (agora or datetime.now()) - quando > timedelta(minutes=5):
        return f"Passou da hora, mas você pediu para lembrar: {item['texto']}. Era para {quando:%d/%m às %H:%M}."
    return f"Ei, lembrete! {item['texto']}."


_agenda: Optional[Agenda] = None


def get_agenda() -> Agenda:
    """Retorna a agenda compartilhada."""
    global _agenda
    if _agenda is None:
        _agenda = Agenda()
    return _agenda
