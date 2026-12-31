"""
core.stt.eco
============
Tira do microfone a voz da própria Nina, que volta pelas caixas de som.
"""

import logging
import threading

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

_TAXA = 16000
# O cancelador do WebRTC trabalha com quadros de 10 ms
_QUADRO = _TAXA // 100
# Reserva entre o que toca e o que é captado, para absorver variações (80 ms).
# É menos que o atraso das caixas e do microfone, senão o eco chegaria antes.
_RESERVA = _TAXA * 8 // 100
_RESERVA_MAXIMA = _TAXA // 4


class CanceladorDeEco:
    """Compara o que toca nas caixas com o que o microfone capta.

    tocar() e capturar() são chamados pelas placas de som, em tempo real, e
    mantêm os dois sons alinhados; limpar() pode vir depois. Sem a biblioteca
    do WebRTC, o áudio volta como veio.
    """

    def __init__(self) -> None:
        self._trava = threading.Lock()
        self._tocando = np.zeros(0, dtype=np.float32)
        self._apm = None
        self.reiniciar()

    def reiniciar(self) -> None:
        """Recomeça do zero, quando a saída de som é aberta de novo."""
        self._entrada = np.zeros((0, 2), dtype=np.float32)
        self._saida = np.zeros(_QUADRO, dtype=np.float32)
        try:
            from livekit import rtc

            self._quadro = rtc.AudioFrame
            self._apm = rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)
        except Exception as erro:
            logger.warning("Cancelamento de eco indisponível: %r", erro)

    def tocar(self, bloco: np.ndarray, sample_rate: int) -> None:
        """Recebe tudo o que vai para as caixas, inclusive o silêncio."""
        convertido = resample_poly(bloco, _TAXA, sample_rate).astype(np.float32)
        with self._trava:
            if len(self._tocando) == 0:
                self._tocando = np.zeros(_RESERVA, dtype=np.float32)
            self._tocando = np.concatenate([self._tocando, convertido])
            if len(self._tocando) > _RESERVA_MAXIMA:
                self._tocando = self._tocando[-_RESERVA:]

    def capturar(self, audio: np.ndarray) -> np.ndarray:
        """Junta ao áudio do microfone o que as caixas tocavam."""
        with self._trava:
            tocado = self._tocando[: len(audio)]
            self._tocando = self._tocando[len(audio) :]
        return np.column_stack([audio, np.pad(tocado, (0, len(audio) - len(tocado)))])

    def _para_quadro(self, audio: np.ndarray):
        inteiros = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        return self._quadro(bytearray(inteiros.tobytes()), _TAXA, 1, len(inteiros))

    def limpar(self, captado: np.ndarray) -> np.ndarray:
        """Devolve o áudio de capturar() sem o eco, com 10 ms de atraso."""
        if self._apm is None:
            return captado[:, 0]
        self._entrada = np.concatenate([self._entrada, captado])
        prontos = []
        while len(self._entrada) >= _QUADRO:
            parte, self._entrada = self._entrada[:_QUADRO], self._entrada[_QUADRO:]
            self._apm.process_reverse_stream(self._para_quadro(parte[:, 1]))
            quadro = self._para_quadro(parte[:, 0])
            self._apm.process_stream(quadro)
            prontos.append(np.frombuffer(quadro.data, dtype=np.int16).astype(np.float32) / 32767)
        self._saida = np.concatenate([self._saida, *prontos])
        limpo, self._saida = self._saida[: len(captado)], self._saida[len(captado) :]
        return limpo
