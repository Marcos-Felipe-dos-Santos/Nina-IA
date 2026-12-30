"""
Nina IA - Assistente pessoal de voz com IA
==========================================
Ponto de entrada principal do sistema.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from core.utils.config_loader import carregar_config


def configurar_logging(nivel: str = "INFO") -> None:
    """Configura o sistema de logging global."""
    logging.basicConfig(
        level=getattr(logging, nivel.upper(), logging.INFO),
        format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    for lib in (
        "torch",
        "lightning",
        "pytorch_lightning",
        "torchaudio",
        "numba",
        "httpcore",
        "httpx",
        "urllib3",
        "filelock",
    ):
        logging.getLogger(lib).setLevel(logging.ERROR)


def warmup_modelos(config: dict) -> dict:
    """Pre-carrega os componentes pesados antes do loop principal."""
    componentes = {}
    total_etapas = 4
    inicio = time.perf_counter()

    print(f"\n  [1/{total_etapas}] Carregando Whisper STT...", end=" ", flush=True)
    t0 = time.perf_counter()
    from core.stt.transcriber import WhisperTranscriber

    transcritor = WhisperTranscriber()
    transcritor._carregar_modelo()
    # A primeira transcricao e lenta; faz com silencio antes da conversa.
    transcritor.transcrever_array(np.zeros(16000, dtype=np.float32), 16000)
    componentes["transcritor"] = transcritor
    print(f"OK ({time.perf_counter() - t0:.1f}s)")

    print(f"  [2/{total_etapas}] Carregando silero-vad...", end=" ", flush=True)
    t0 = time.perf_counter()
    from core.stt.microphone import MicrophoneCapture

    microfone = MicrophoneCapture()
    microfone._carregar_vad()
    componentes["microfone"] = microfone
    print(f"OK ({time.perf_counter() - t0:.1f}s)")

    tts_config = config.get("tts", {})
    tts_provider = tts_config.get("provider", "kokoro").lower()
    tts_label = "Edge Neural pt-BR" if tts_provider == "edge" else "Kokoro"
    print(f"  [3/{total_etapas}] Carregando {tts_label}...", end=" ", flush=True)
    t0 = time.perf_counter()
    if tts_provider == "edge":
        from core.tts.edge_synthesizer import EdgeTTSSynthesizer

        sintetizador = EdgeTTSSynthesizer()
    else:
        from core.tts.synthesizer import KokoroSynthesizer

        sintetizador = KokoroSynthesizer()
    sintetizador._carregar_pipeline()
    componentes["sintetizador"] = sintetizador
    print(f"OK ({time.perf_counter() - t0:.1f}s)")

    if config.get("memory", {}).get("enabled", True):
        print(
            f"  [4/{total_etapas}] Carregando ChromaDB + embeddings...",
            end=" ",
            flush=True,
        )
        t0 = time.perf_counter()
        from core.memory.manager import get_memory_manager

        memoria = get_memory_manager()
        memoria._inicializar()
        memoria._embedding_fn(["aquecimento"])
        componentes["memoria"] = memoria
        print(f"OK ({time.perf_counter() - t0:.1f}s)")
    else:
        print(f"  [4/{total_etapas}] Memoria desabilitada, pulando.")

    total_s = time.perf_counter() - inicio
    print(f"\n  Warmup completo em {total_s:.1f}s.\n")

    return componentes


def exibir_banner(config: dict) -> None:
    """Exibe o banner de inicializacao com status dos modulos."""
    config_tts = config.get("tts", {})
    provider_tts = config_tts.get("provider", "kokoro").lower()
    nome_tts = "TTS (Edge Neural pt-BR)" if provider_tts == "edge" else "TTS (Kokoro)"

    modulos = {
        "STT (Whisper)": True,
        nome_tts: True,
        "LLM": True,
        "Memoria (ChromaDB)": config.get("memory", {}).get("enabled", True),
        "Tools (Function Calling)": True,
        "Visao (Gemini Vision)": config.get("vision", {}).get("enabled", True),
        "Avatar (VTube Studio)": config.get("avatar", {}).get("enabled", False),
        "Dashboard (FastAPI)": True,
    }

    config_llm = config.get("llm", {})
    provider_llm = os.environ.get("LLM_PROVIDER", config_llm.get("provider", "gemini")).lower()

    if provider_llm == "ollama":
        modelo_llm = f"Ollama ({config_llm.get('ollama_model', 'llama3')})"
    else:
        modelo_llm = f"Gemini ({config_llm.get('gemini_model', 'gemini-3.5-flash-lite')})"

    modelo_stt = config.get("stt", {}).get("model_name", "small")
    modo_visao = config.get("vision", {}).get("mode", "manual")
    descricao_tts = (
        f"Edge ({config_tts.get('edge_voice', 'pt-BR-FranciscaNeural')})"
        if provider_tts == "edge"
        else f"Kokoro ({config_tts.get('kokoro_voice', 'pf_dora')})"
    )

    print()
    print("=" * 60)
    print("  N I N A   I A  - Assistente de Voz (v1.0.0)")
    print("=" * 60)
    print(f"  Provider LLM: {provider_llm.upper()}")
    for nome, ativo in modulos.items():
        status = "OK" if ativo else "OFF"
        print(f"  [{status}] {nome}")
    print("-" * 60)
    print(f"  Modelo LLM: {modelo_llm}")
    print(f"  Modelo STT: whisper/{modelo_stt}")
    print(f"  TTS ativo:  {descricao_tts}")
    print(f"  Visao:      modo {modo_visao}")
    porta = config.get("dashboard", {}).get("port", 8000)
    print(f"  Dashboard:  http://localhost:{porta}")
    print("  Pressione Ctrl+C para encerrar")
    print("=" * 60)
    print()


def iniciar_janela(config: dict) -> subprocess.Popen | None:
    """Abre a janela flutuante do avatar em um processo separado."""
    ligada = config.get("overlay", {}).get("enabled", False)
    if not ligada or not config.get("avatar", {}).get("enabled", False):
        return None
    # Em outro grupo, o Ctrl+C do terminal chega so a Nina, que fecha a janela.
    return subprocess.Popen(
        [sys.executable, "-m", "core.avatar.janela"],
        cwd=Path(__file__).resolve().parent,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )


def _encerrar_por_sinal(signum, frame) -> None:
    """Trata SIGTERM como Ctrl+C, para usar o mesmo encerramento."""
    raise KeyboardInterrupt


def main() -> None:
    """Funcao principal do programa."""
    config = carregar_config()
    nivel_log = config.get("general", {}).get("log_level", "INFO")
    configurar_logging(nivel_log)

    # O Ctrl+C fica com o asyncio, que cancela o pipeline e libera os recursos.
    signal.signal(signal.SIGTERM, _encerrar_por_sinal)

    try:
        print("  Inicializando Nina IA...")
        componentes = warmup_modelos(config)
        exibir_banner(config)

        from core.pipeline import NinaPipeline
        from dashboard.api import start_dashboard

        config_dashboard = config.get("dashboard", {})
        start_dashboard(
            host=config_dashboard.get("host", "127.0.0.1"),
            port=config_dashboard.get("port", 8000),
        )

        pipeline = NinaPipeline()
        pipeline.transcritor = componentes["transcritor"]
        pipeline.microfone = componentes["microfone"]
        pipeline.sintetizador = componentes["sintetizador"]
        janela = iniciar_janela(config)
        try:
            pipeline.executar_sync()
        finally:
            if janela is not None:
                janela.terminate()

    except KeyboardInterrupt:
        print(f"\n[{datetime.now():%H:%M:%S}] Nina desligando. Ate logo!")
    except Exception as exc:
        logging.exception("Erro fatal: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
