"""
core.stt.transcriber
====================
Transcrição de áudio com faster-whisper.
Recebe áudio (numpy array ou arquivo) e retorna texto + latência.
"""

import logging
import re
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import soundfile as sf

from core.utils.config_loader import obter_secao

logger = logging.getLogger(__name__)

_TAXA_WHISPER = 16000
# Acima desta probabilidade de não haver fala, o trecho é ignorado
_SEM_FALA = 0.8
# Abaixo disto, o Whisper está adivinhando
_CONFIANCA_MINIMA = -1.0
# Frases de vídeos, que o Whisper escreve quando não entende um trecho curto
_INVENTADO = re.compile(
    r"inscreva-se|pr[óo]ximo v[íi]deo|legendas? (pela|por)|amara\.org|abra[çc]o a todos"
    r"|obrigad[oa] por assistir",
    re.IGNORECASE,
)


class WhisperTranscriber:
    """Transcreve áudio usando faster-whisper.

    Carrega o modelo uma vez (lazy loading) e o reutiliza.

    Attributes:
        model_name: Nome do modelo Whisper (tiny, base, small, medium, large-v3).
        device: Dispositivo de computação ('cuda' ou 'cpu').
        compute_type: Tipo de computação ('float16', 'int8', etc.).
        language: Idioma forçado para transcrição.
    """

    def __init__(self) -> None:
        """Inicializa o transcritor com parâmetros do config.yaml."""
        config_stt = obter_secao("stt")

        self.model_name: str = config_stt.get("model_name", "small")
        self.device: str = config_stt.get("device", "cuda")
        self.compute_type: str = config_stt.get("compute_type", "float16")
        self.language: Optional[str] = config_stt.get("language", "pt")
        self.beam_size: int = config_stt.get("beam_size", 5)
        self.hotwords: Optional[str] = config_stt.get("hotwords")

        # Modelo será carregado sob demanda
        self._modelo = None

        logger.info(
            f"WhisperTranscriber configurado: "
            f"model={self.model_name}, device={self.device}, "
            f"compute_type={self.compute_type}, language={self.language}"
        )

    def _carregar_modelo(self) -> Any:
        """Carrega o modelo Whisper (lazy loading), usando CPU se não houver CUDA."""
        if self._modelo is None:
            # O torch vem antes porque traz as DLLs de CUDA usadas pelo CTranslate2.
            import torch
            from faster_whisper import WhisperModel

            if self.device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA indisponível. Usando CPU para a transcrição.")
                self.device, self.compute_type = "cpu", "int8"

            logger.info(
                f"Carregando modelo Whisper '{self.model_name}' em '{self.device}'..."
            )
            opcoes = {"device": self.device, "compute_type": self.compute_type}
            try:
                # Já baixado: carrega sem depender da internet
                self._modelo = WhisperModel(self.model_name, local_files_only=True, **opcoes)
            except Exception as erro:
                logger.info("Baixando o modelo Whisper (%r)...", erro)
                self._modelo = WhisperModel(self.model_name, **opcoes)
            logger.info("Modelo Whisper carregado com sucesso.")

        return self._modelo

    def _transcrever(self, audio: np.ndarray) -> Tuple[str, float]:
        """Transcreve um array float32 mono de 16 kHz."""
        modelo = self._carregar_modelo()

        inicio = time.perf_counter()
        segmentos, _ = modelo.transcribe(
            audio, language=self.language, beam_size=self.beam_size, hotwords=self.hotwords
        )
        # Os segmentos são gerados sob demanda: juntá-los executa a transcrição.
        # Com ruído, o Whisper inventa frases e avisa que não havia fala.
        texto = " ".join(
            seg.text.strip()
            for seg in segmentos
            if seg.no_speech_prob < _SEM_FALA
            and seg.avg_logprob > _CONFIANCA_MINIMA
            and not _INVENTADO.search(seg.text)
        ).strip()
        latencia_ms = (time.perf_counter() - inicio) * 1000

        logger.info(f"Transcrição concluída em {latencia_ms:.0f}ms: '{texto[:80]}'")
        return texto, latencia_ms

    def transcrever_array(
        self, audio: np.ndarray, sample_rate: int = _TAXA_WHISPER
    ) -> Tuple[str, float]:
        """Transcreve um array numpy de áudio.

        Args:
            audio: Array numpy float32 normalizado [-1.0, 1.0].
            sample_rate: Taxa de amostragem do áudio.

        Returns:
            Tupla (texto_transcrito, latencia_ms).
        """
        if sample_rate != _TAXA_WHISPER:
            total = int(len(audio) * _TAXA_WHISPER / sample_rate)
            audio = np.interp(
                np.arange(total) * sample_rate / _TAXA_WHISPER,
                np.arange(len(audio)),
                audio,
            )

        return self._transcrever(np.asarray(audio, dtype=np.float32))

    def transcrever_arquivo(self, caminho: str | Path) -> Tuple[str, float]:
        """Transcreve um arquivo de áudio (WAV, MP3, etc.).

        Args:
            caminho: Caminho para o arquivo de áudio.

        Returns:
            Tupla (texto_transcrito, latencia_ms).

        Raises:
            FileNotFoundError: Se o arquivo não existir.
        """
        caminho = Path(caminho)
        if not caminho.exists():
            raise FileNotFoundError(f"Arquivo de áudio não encontrado: {caminho}")

        # soundfile em vez do leitor do faster-whisper, que quebra com PyAV novo.
        audio, sample_rate = sf.read(str(caminho), dtype="float32", always_2d=True)
        return self.transcrever_array(audio.mean(axis=1), sample_rate)
