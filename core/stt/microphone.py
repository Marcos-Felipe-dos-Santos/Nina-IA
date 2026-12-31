"""
core.stt.microphone
===================
Captura de áudio do microfone com sounddevice.
Integra silero-vad para detecção automática de fala (VAD).
"""

import logging
import wave
from collections import deque
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import sounddevice as sd
import torch

from core.utils.config_loader import obter_secao

logger = logging.getLogger(__name__)

# Duração máxima de uma única fala, contada depois que ela começa.
_MAX_FALA_SEGUNDOS = 60.0


class MicrophoneCapture:
    """Captura áudio do microfone com suporte a VAD (Voice Activity Detection).

    Attributes:
        sample_rate: Taxa de amostragem em Hz.
        chunk_size: Número de amostras por frame.
        vad_threshold: Limiar de confiança para detecção de fala.
        device_index: Índice ou parte do nome do microfone (None = padrão).
    """

    def __init__(self) -> None:
        """Inicializa a captura com parâmetros do config.yaml."""
        config_vad = obter_secao("vad")
        config_stt = obter_secao("stt")

        self.sample_rate: int = config_vad.get("sample_rate", 16000)
        self.chunk_size: int = config_vad.get("chunk_size", 512)
        self.vad_threshold: float = config_vad.get("threshold", 0.5)
        self.min_silence_ms: int = config_vad.get("min_silence_duration_ms", 700)
        self.speech_pad_ms: int = config_vad.get("speech_pad_ms", 300)
        self.device_index: Optional[Union[int, str]] = config_stt.get("device_index")

        # Modelo VAD será carregado sob demanda
        self._vad_model = None
        self._vad_iterator = None

        logger.info(
            f"MicrophoneCapture configurado: "
            f"sample_rate={self.sample_rate}, chunk_size={self.chunk_size}"
        )

    def _carregar_vad(self) -> None:
        """Carrega o modelo silero-vad (lazy loading)."""
        if self._vad_model is None:
            from silero_vad import load_silero_vad, VADIterator

            logger.info("Carregando modelo silero-vad...")
            self._vad_model = load_silero_vad()
            self._vad_iterator = VADIterator(
                self._vad_model,
                sampling_rate=self.sample_rate,
                threshold=self.vad_threshold,
                min_silence_duration_ms=self.min_silence_ms,
                speech_pad_ms=self.speech_pad_ms,
            )
            logger.info("Modelo silero-vad carregado com sucesso.")

    def _abrir_stream(self) -> sd.InputStream:
        """Cria o stream de entrada mono em float32."""
        return sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_size,
            device=self.device_index,
        )

    def gravar_segundos(self, duracao_segundos: float = 3.0) -> np.ndarray:
        """Grava um número fixo de segundos do microfone.

        Args:
            duracao_segundos: Duração da gravação em segundos.

        Returns:
            Array numpy float32 normalizado com o áudio capturado.
        """
        total = int(self.sample_rate * duracao_segundos)
        with self._abrir_stream() as stream:
            dados, _ = stream.read(total)

        audio = dados[:, 0].copy()
        logger.info(f"Gravação concluída: {len(audio) / self.sample_rate:.2f}s")
        return audio

    def gravar_com_vad(
        self,
        timeout_segundos: float = 30.0,
        deve_parar: Optional[Callable[[], bool]] = None,
        parar_se_calado: Optional[Callable[[], bool]] = None,
    ) -> Optional[np.ndarray]:
        """Grava do microfone com detecção automática de fala via VAD.

        Guarda os instantes anteriores à detecção para não cortar o começo
        da fala.

        Args:
            timeout_segundos: Tempo máximo de espera até a fala começar.
            deve_parar: Função consultada a cada frame; True interrompe a
                escuta e descarta o áudio.
            parar_se_calado: Como deve_parar, mas espera a fala em andamento
                terminar.

        Returns:
            Array numpy float32 com o áudio da fala, ou None se não houver fala.
        """
        self._carregar_vad()
        self._vad_iterator.reset_states()

        frames_por_segundo = self.sample_rate / self.chunk_size
        max_espera = int(timeout_segundos * frames_por_segundo)
        max_fala = int(_MAX_FALA_SEGUNDOS * frames_por_segundo)
        # O VAD só confirma a fala alguns frames depois de ela começar.
        pre_frames = int(self.speech_pad_ms / 1000 * frames_por_segundo) + 4

        anteriores: deque = deque(maxlen=pre_frames)
        fala: list = []
        falando = False
        espera = 0

        print("🎤 Ouvindo... (fale algo)")

        try:
            with self._abrir_stream() as stream:
                while True:
                    if deve_parar is not None and deve_parar():
                        return None

                    dados, _ = stream.read(self.chunk_size)
                    frame = dados[:, 0].copy()
                    evento = self._vad_iterator(torch.from_numpy(frame)) or {}

                    if falando:
                        fala.append(frame)
                        if "end" in evento or len(fala) >= max_fala:
                            print("🔇 Fim da fala detectado.")
                            break
                    elif "start" in evento:
                        falando = True
                        fala = [*anteriores, frame]
                        print("🗣️  Fala detectada!")
                    else:
                        if parar_se_calado is not None and parar_se_calado():
                            return None
                        anteriores.append(frame)
                        espera += 1
                        if espera >= max_espera:
                            logger.info("Nenhuma fala detectada dentro do timeout.")
                            return None
        finally:
            self._vad_iterator.reset_states()

        audio = np.concatenate(fala)
        logger.info(f"Áudio capturado: {len(audio) / self.sample_rate:.2f}s")
        return audio

    def salvar_wav(self, audio: np.ndarray, caminho: str | Path) -> Path:
        """Salva um array de áudio float32 como arquivo WAV.

        Args:
            audio: Array numpy float32 normalizado [-1.0, 1.0].
            caminho: Caminho do arquivo WAV de saída.

        Returns:
            Path do arquivo salvo.
        """
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)

        audio_int16 = (audio * 32767).astype(np.int16)

        with wave.open(str(caminho), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit = 2 bytes
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())

        logger.info(f"Áudio salvo em: {caminho}")
        return caminho

    def encerrar(self) -> None:
        """Mantido por compatibilidade: cada gravação já fecha o próprio stream."""
