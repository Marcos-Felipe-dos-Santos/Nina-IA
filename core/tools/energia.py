"""
core.tools.energia
==================
Desligar e reiniciar o computador, sempre em duas etapas: a Nina pede, e só
uma fala seguinte do usuário pode confirmar.
"""

import logging
import re
import subprocess
import sys
import threading
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

_COMANDOS = {"desligar": "/s", "reiniciar": "/r"}
# Tempo para o usuário desistir depois de confirmar
_ESPERA_MINIMA = 30.0

_DESISTENCIA = re.compile(
    r"\b(cancel\w*|n[ãa]o|par[ae]|espera|pera[íi]?|deixa|desist\w*|aborta\w*)\b", re.IGNORECASE
)

_trava = threading.Lock()
_turno = 0
_pedido: Optional[Tuple[int, str, int]] = None  # turno, ação, minutos
_contagem: Optional[threading.Timer] = None


def novo_turno() -> None:
    """Avisa que o usuário falou de novo."""
    global _turno
    with _trava:
        _turno += 1


def _executar(acao: str) -> None:
    """Pede ao Windows, sem forçar: programas com trabalho aberto podem segurar."""
    logger.warning("Executando: %s o computador", acao)
    subprocess.run(["shutdown", _COMANDOS[acao], "/t", "0"], check=False)


def pedir(acao: str, minutos: int) -> str:
    """Registra o pedido e devolve a pergunta de confirmação."""
    global _pedido
    if acao not in _COMANDOS:
        return "Ação inválida. Use 'desligar' ou 'reiniciar'."
    if sys.platform != "win32":
        return "Isso só funciona no Windows."
    with _trava:
        _pedido = (_turno, acao, max(0, int(minutos)))
    prazo = f"em {minutos} minutos" if minutos > 0 else "agora"
    return f"AINDA NÃO EXECUTADO. Pergunte ao usuário se ele confirma {acao} o computador {prazo}."


def confirmar() -> str:
    """Inicia a contagem, se o usuário respondeu na fala seguinte ao pedido."""
    global _pedido, _contagem
    with _trava:
        if _pedido is None:
            return "Não há nada para confirmar."
        turno, acao, minutos = _pedido
        if _turno == turno:
            return "O usuário ainda não respondeu. Pergunte e espere a resposta dele."
        _pedido = None
        if _turno != turno + 1:
            return "O pedido expirou. Se o usuário ainda quiser, comece de novo."
        if _contagem is not None:
            _contagem.cancel()
        _contagem = threading.Timer(max(_ESPERA_MINIMA, minutos * 60), _executar, [acao])
        _contagem.daemon = True
        _contagem.start()
    prazo = f"{minutos} minutos" if minutos > 0 else "30 segundos"
    return f"Combinado: vou {acao} em {prazo}. Diga que dá para cancelar até lá."


def cancelar_se_pedido(fala: str) -> bool:
    """Cancela a contagem se a fala parece uma desistência.

    Não depende do modelo entender: na dúvida, o computador fica ligado.
    """
    with _trava:
        contando = _contagem is not None and _contagem.is_alive()
    if not contando or not _DESISTENCIA.search(fala):
        return False
    cancelar()
    return True


def cancelar() -> str:
    """Cancela o pedido ou a contagem em andamento."""
    global _pedido, _contagem
    with _trava:
        havia = _pedido is not None or (_contagem is not None and _contagem.is_alive())
        if _contagem is not None:
            _contagem.cancel()
        _pedido = _contagem = None
    return "Cancelado." if havia else "Não havia nada programado."
