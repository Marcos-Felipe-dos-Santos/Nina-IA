"""
core.tts.fala
=============
Fala a resposta enquanto ela ainda chega: divide em frases, recebe o áudio
em blocos e toca com a boca do avatar sincronizada.
"""

import contextlib
import logging
import queue
import re
import threading
import time
from typing import AsyncIterator, Callable, Iterable, Iterator, Optional

import numpy as np
import sounddevice as sd

from core.avatar.face import calcular_niveis

logger = logging.getLogger(__name__)

_LIMIAR_DE_SILENCIO = 0.01
# Pausa entre frases, em segundos
_PAUSA_FINAL = 0.2

# Frases menores que isto são juntadas à seguinte, para não picotar a fala
_MINIMO_DE_CARACTERES = 15

_FIM_DE_FRASE = re.compile(r"[.!?…]+[\"')\]]*\s+")


async def dividir_em_frases(trechos: AsyncIterator[str]) -> AsyncIterator[str]:
    """Agrupa os trechos do modelo em frases completas."""
    pendente = ""
    async for trecho in trechos:
        pendente += trecho
        inicio = 0
        for fim in _FIM_DE_FRASE.finditer(pendente):
            if fim.end() - inicio >= _MINIMO_DE_CARACTERES:
                yield pendente[inicio : fim.end()].strip()
                inicio = fim.end()
        pendente = pendente[inicio:]
    if pendente.strip():
        yield pendente.strip()


class Fala:
    """Áudio de uma frase, disponível em blocos enquanto é sintetizado.

    Uma thread consome a síntese. O silêncio das pontas é descartado, deixando
    só uma pausa curta no final.
    """

    def __init__(self, blocos: Iterable[np.ndarray], sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self._fila: queue.Queue = queue.Queue()
        self._primeiro: Optional[np.ndarray] = None
        self._erro: Optional[Exception] = None
        threading.Thread(target=self._produzir, args=(blocos,), daemon=True).start()

    def _produzir(self, blocos: Iterable[np.ndarray]) -> None:
        silencio = np.zeros(0, dtype=np.float32)
        comecou = False
        try:
            for bloco in blocos:
                audiveis = np.flatnonzero(np.abs(bloco) > _LIMIAR_DE_SILENCIO)
                if len(audiveis) == 0:
                    if comecou:
                        silencio = np.concatenate([silencio, bloco])
                    continue
                inicio = 0 if comecou else max(0, audiveis[0] - int(0.03 * self.sample_rate))
                fim = audiveis[-1] + 1
                self._fila.put(np.concatenate([silencio, bloco[inicio:fim]]))
                silencio, comecou = bloco[fim:], True
            self._fila.put(silencio[: int(_PAUSA_FINAL * self.sample_rate)])
        except Exception as erro:
            self._erro = erro
        finally:
            self._fila.put(None)

    def esperar_inicio(self) -> None:
        """Espera o primeiro bloco; repassa o erro se a síntese falhar antes."""
        self._primeiro = self._fila.get()
        if self._primeiro is None and self._erro is not None:
            raise self._erro

    def __iter__(self) -> Iterator[np.ndarray]:
        bloco = self._primeiro if self._primeiro is not None else self._fila.get()
        while bloco is not None:
            yield bloco
            bloco = self._fila.get()
        if self._erro is not None:
            logger.warning("A síntese da frase foi interrompida: %r", self._erro)


class Reprodutor:
    """Toca as falas e informa ao avatar a abertura da boca."""

    def __init__(self) -> None:
        # Recebe (níveis da boca, instante em que o som começa)
        self.ao_iniciar_fala: Optional[Callable[[np.ndarray, float], None]] = None
        self._parar = threading.Event()

    def parar(self) -> None:
        """Interrompe a fala em andamento e as seguintes, até preparar()."""
        self._parar.set()

    def preparar(self) -> None:
        """Libera a reprodução depois de um parar()."""
        self._parar.clear()

    def tocar(self, fala: Fala, dispositivo_extra: Optional[int] = None) -> None:
        """Toca uma fala até o fim, também no dispositivo extra, se houver."""
        dispositivos = [None] if dispositivo_extra is None else [None, dispositivo_extra]
        with contextlib.ExitStack() as pilha:
            saidas = [
                pilha.enter_context(
                    sd.OutputStream(
                        samplerate=fala.sample_rate, channels=1, dtype="float32", device=d
                    )
                )
                for d in dispositivos
            ]
            tocado = np.zeros(0, dtype=np.float32)
            inicio = 0.0
            for bloco in fala:
                if len(tocado) == 0:
                    inicio = time.monotonic() + saidas[0].latency
                tocado = np.concatenate([tocado, bloco])
                if self.ao_iniciar_fala is not None:
                    self.ao_iniciar_fala(calcular_niveis(tocado, fala.sample_rate), inicio)
                for i in range(0, len(bloco), 2048):
                    if self._parar.is_set():
                        for saida in saidas:
                            saida.abort()
                        return
                    for saida in saidas:
                        saida.write(bloco[i : i + 2048].reshape(-1, 1))
