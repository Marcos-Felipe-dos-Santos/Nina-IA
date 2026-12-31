"""
core.tts.fala
=============
Fala a resposta enquanto ela ainda chega: divide em frases, recebe o áudio
em blocos e toca com a boca do avatar sincronizada.
"""

import logging
import queue
import re
import threading
import time
from typing import AsyncIterator, Callable, Dict, Iterable, Iterator, Optional

import numpy as np
import sounddevice as sd

from core.avatar.face import calcular_niveis

logger = logging.getLogger(__name__)

_LIMIAR_DE_SILENCIO = 0.01
# Pausa entre frases, em segundos
_PAUSA_FINAL = 0.2
# Tempo sem uso até a saída de som ser reaberta
_SEGUNDOS_ABERTA = 60.0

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


class _Saida:
    """Saída de som contínua: toca o que recebe e silêncio no resto do tempo.

    Fica aberta entre as frases para que o atraso das caixas não mude, o que
    atrapalharia o cancelamento de eco.
    """

    def __init__(
        self,
        sample_rate: int,
        dispositivo: Optional[int],
        ao_tocar: Optional[Callable[[np.ndarray, int], None]],
    ) -> None:
        self.sample_rate = sample_rate
        self.usada_em = time.monotonic()
        self._ao_tocar = ao_tocar
        self._trava = threading.Lock()
        self._pendente = np.zeros(0, dtype=np.float32)
        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=dispositivo,
            callback=self._preencher,
        )
        self._stream.start()
        self.latencia: float = self._stream.latency

    def _preencher(self, saida: np.ndarray, total: int, *_) -> None:
        with self._trava:
            bloco, self._pendente = self._pendente[:total], self._pendente[total:]
        saida[: len(bloco), 0] = bloco
        saida[len(bloco) :] = 0
        if self._ao_tocar is not None:
            self._ao_tocar(saida[:, 0].copy(), self.sample_rate)

    def escrever(self, bloco: np.ndarray) -> None:
        with self._trava:
            self._pendente = np.concatenate([self._pendente, bloco])

    def esvaziar(self) -> None:
        """Descarta o que ainda não tocou."""
        with self._trava:
            self._pendente = self._pendente[:0]

    def tocando(self) -> bool:
        return self._stream.active and len(self._pendente) > 0

    def fechar(self) -> None:
        self._stream.abort()
        self._stream.close()


class Reprodutor:
    """Toca as falas e informa ao avatar a abertura da boca."""

    def __init__(self) -> None:
        # Recebe (níveis da boca, instante em que o som começa)
        self.ao_iniciar_fala: Optional[Callable[[np.ndarray, float], None]] = None
        # Recebe tudo o que vai para as caixas e sua taxa, em tempo real
        self.ao_tocar: Optional[Callable[[np.ndarray, int], None]] = None
        # Chamado quando a saída principal é aberta
        self.ao_abrir: Optional[Callable[[], None]] = None
        self._saidas: Dict[Optional[int], _Saida] = {}
        self._parar = threading.Event()

    def parar(self) -> None:
        """Interrompe a fala em andamento e as seguintes, até preparar()."""
        self._parar.set()

    def preparar(self) -> None:
        """Libera a reprodução depois de um parar().

        O aviso anterior continua valendo para a fala que ele interrompeu.
        """
        self._parar = threading.Event()

    def fechar(self) -> None:
        """Fecha as saídas de som; elas reabrem na próxima fala."""
        for saida in self._saidas.values():
            saida.fechar()
        self._saidas.clear()

    def _abrir(self, dispositivo: Optional[int], sample_rate: int) -> _Saida:
        """Reaproveita a saída aberta ou abre outra.

        Depois de um tempo sem uso ela é reaberta, para seguir a saída padrão
        do Windows caso o usuário a tenha trocado.
        """
        saida = self._saidas.get(dispositivo)
        if saida is not None and (
            saida.sample_rate != sample_rate
            or not saida._stream.active
            or time.monotonic() - saida.usada_em > _SEGUNDOS_ABERTA
        ):
            saida.fechar()
            saida = None
        if saida is None:
            principal = dispositivo is None
            if principal and self.ao_abrir is not None:
                self.ao_abrir()
            saida = _Saida(sample_rate, dispositivo, self.ao_tocar if principal else None)
            self._saidas[dispositivo] = saida
        return saida

    def tocar(self, fala: Fala, dispositivo_extra: Optional[int] = None) -> None:
        """Toca uma fala até o fim, também no dispositivo extra, se houver."""
        parar = self._parar
        dispositivos = [None] if dispositivo_extra is None else [None, dispositivo_extra]
        saidas = [self._abrir(d, fala.sample_rate) for d in dispositivos]
        tocado = np.zeros(0, dtype=np.float32)
        inicio = 0.0
        for bloco in fala:
            if parar.is_set():
                break
            if len(tocado) == 0:
                inicio = time.monotonic() + saidas[0].latencia
            tocado = np.concatenate([tocado, bloco])
            for saida in saidas:
                saida.escrever(bloco)
            if self.ao_iniciar_fala is not None:
                self.ao_iniciar_fala(calcular_niveis(tocado, fala.sample_rate), inicio)
        while saidas[0].tocando() and not parar.wait(0.01):
            pass
        for saida in saidas:
            saida.usada_em = time.monotonic()
            if parar.is_set():
                saida.esvaziar()
