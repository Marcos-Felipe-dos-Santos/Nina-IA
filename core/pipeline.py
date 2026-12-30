"""
core.pipeline
=============
Pipeline principal da Nina IA.
Une STT -> Memoria -> LLM (com Tools) -> TTS em um loop continuo.
Emite eventos para o dashboard em tempo real.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime
from typing import List, Optional

from core.avatar.emotion import detect_emotion, separar_emocao
from core.avatar.vtube import VTubeController
from core.llm.client import NinaLLM
from core.memory.manager import get_memory_manager
from core.stt.microphone import MicrophoneCapture
from core.stt.transcriber import WhisperTranscriber
from core.tools.executor import ToolExecutor
from core.tts.edge_synthesizer import EdgeTTSSynthesizer
from core.tts.fala import Fala, Reprodutor, dividir_em_frases
from core.tts.synthesizer import KokoroSynthesizer
from core.utils.config_loader import carregar_config
from core.utils.latency import LatencyTracker
from dashboard.events import NinaState, event_bus

logger = logging.getLogger(__name__)

# Máximo de caracteres falados em uma resposta
_LIMITE_DE_VOZ = 200


def _truncar_para_voz(texto: str, limite: int = _LIMITE_DE_VOZ) -> str:
    """Trunca o texto na ultima pontuacao natural antes do limite.

    Args:
        texto: Texto original a ser convertido em audio.
        limite: Numero maximo de caracteres desejado.

    Returns:
        Texto reduzido de forma natural para leitura em voz.
    """
    texto_limpo = " ".join((texto or "").split()).strip()
    if len(texto_limpo) <= limite:
        return texto_limpo

    pontuacoes = ".!?:;,"
    ultimo_corte = -1
    for indice, caractere in enumerate(texto_limpo[:limite]):
        if caractere in pontuacoes:
            ultimo_corte = indice

    if ultimo_corte >= 0:
        return texto_limpo[: ultimo_corte + 1].strip()

    ultimo_espaco = texto_limpo.rfind(" ", 0, limite)
    if ultimo_espaco > 0:
        return texto_limpo[:ultimo_espaco].strip()

    return texto_limpo[:limite].strip()


class NinaPipeline:
    """Pipeline completo: ouvir -> lembrar -> pensar -> responder -> salvar."""

    def __init__(self) -> None:
        """Inicializa todos os componentes do pipeline."""
        logger.info("Inicializando pipeline Nina IA...")

        self.config = carregar_config()
        self.microfone = MicrophoneCapture()
        self.transcritor = WhisperTranscriber()
        self.memoria = get_memory_manager()
        self.tools = ToolExecutor()
        self.llm = NinaLLM()
        self.tts_provider = self.config.get("tts", {}).get("provider", "kokoro").lower()
        self.sintetizador = self._criar_sintetizador()
        self.reprodutor = Reprodutor()
        self.tracker = LatencyTracker()
        self._parar = threading.Event()

        self.llm.configurar_tools(self.tools.get_tools_for_gemini())

        self.avatar_enabled = self.config.get("avatar", {}).get("enabled", False)
        if self.avatar_enabled:
            port = self.config.get("avatar", {}).get("vtube_port", 8001)
            plugin_name = self.config.get("avatar", {}).get("plugin_name", "Nina IA")
            self.vtube = VTubeController(port=port, plugin_name=plugin_name)
        else:
            self.vtube = None

        logger.info("Pipeline inicializado com sucesso.")

    def _criar_sintetizador(self):
        """Cria o sintetizador conforme o provider ativo."""
        if self.tts_provider == "edge":
            try:
                logger.info("Inicializando Edge TTS como provider principal.")
                return EdgeTTSSynthesizer()
            except Exception as exc:
                logger.warning(
                    "Falha ao inicializar Edge TTS. Fazendo fallback para Kokoro. Erro: %s",
                    exc,
                )
                self.tts_provider = "kokoro"

        logger.info("Inicializando Kokoro como provider de TTS.")
        return KokoroSynthesizer()

    def _abrir_fala(self, texto: str) -> Fala:
        """Espera o começo do áudio de uma frase; usa o Kokoro se o Edge falhar."""
        try:
            fala = self.sintetizador.abrir_fala(texto)
            fala.esperar_inicio()
            return fala
        except Exception as exc:
            if self.tts_provider == "kokoro":
                raise
            logger.warning("Edge TTS falhou. Fazendo fallback para Kokoro: %s", exc)
            self.tts_provider = "kokoro"
            self.sintetizador = KokoroSynthesizer()
            fala = self.sintetizador.abrir_fala(texto)
            fala.esperar_inicio()
            return fala

    def _tocar(self, fala: Fala) -> None:
        """Toca uma frase com a boca do avatar sincronizada."""
        self.reprodutor.ao_iniciar_fala = self.vtube.iniciar_fala if self.vtube else None
        if not self._parar.is_set():
            extra = None
            if self.tts_provider == "edge":
                extra = self.sintetizador._encontrar_dispositivo_virtual()
            self.reprodutor.tocar(fala, extra)

    async def _mostrar_emocao(self, marcada: Optional[str], frase: str) -> None:
        """Mostra no avatar a emoção marcada pelo modelo ou a deduzida da frase."""
        if not (self.vtube and self.vtube.connected):
            return
        palavras = self.config.get("avatar", {}).get("keywords", {})
        emocao = marcada or detect_emotion(frase, palavras)
        print(f"[{self._timestamp()}] Emocao: {emocao}")
        await self.vtube.trigger_expression(emocao)

    async def _responder(self, prompt: str) -> str:
        """Fala a resposta frase a frase, enquanto o modelo ainda escreve.

        As frases são sintetizadas em paralelo e tocadas em ordem.

        Args:
            prompt: Mensagem do usuário, já com as memórias.

        Returns:
            Texto completo da resposta, sem a marcação de emoção.
        """
        emocoes = self.config.get("avatar", {}).get("expressions", {})
        frases: List[str] = []
        audios: List[asyncio.Task] = []
        fila: asyncio.Queue = asyncio.Queue()

        async def pensar() -> None:
            falados = 0
            try:
                async for bruta in dividir_em_frases(self.llm.conversar(prompt)):
                    emocao, frase = separar_emocao(bruta, emocoes)
                    if not frase.strip():
                        continue
                    if not frases:
                        self.tracker.finalizar("LLM")
                        self.tracker.iniciar("TTS")
                    frases.append(frase.strip())

                    if falados < _LIMITE_DE_VOZ:
                        voz = _truncar_para_voz(frase, _LIMITE_DE_VOZ - falados)
                        falados = falados + len(voz) if voz == frase.strip() else _LIMITE_DE_VOZ
                        audios.append(asyncio.create_task(asyncio.to_thread(self._abrir_fala, voz)))
                        if len(frases) == 1:
                            # Antes da fala: trocar a expressão fecha a boca.
                            await self._mostrar_emocao(emocao, frase)
                        fila.put_nowait(audios[-1])
            finally:
                fila.put_nowait(None)

        self.tracker.iniciar("LLM")
        self.reprodutor.preparar()
        pensando = asyncio.create_task(pensar())
        try:
            while (tarefa := await fila.get()) is not None:
                fala = await tarefa
                if self.tracker.obter_latencia("TTS") is None:
                    self.tracker.finalizar("TTS")
                    event_bus.set_state(NinaState.SPEAKING)
                    self.tracker.exibir()
                await asyncio.to_thread(self._tocar, fala)
            await pensando
        finally:
            for tarefa in (pensando, *audios):
                tarefa.cancel()

        resposta = " ".join(frases)
        print(f"🤖 Nina: {resposta}")
        return resposta

    def parar(self) -> None:
        """Interrompe a escuta e a fala em andamento."""
        self._parar.set()
        self.reprodutor.parar()
        if self.vtube:
            self.vtube.parar_fala()

    def _deve_parar_de_ouvir(self) -> bool:
        """Sai do microfone ao encerrar ou ao chegar mensagem do painel."""
        return self._parar.is_set() or event_bus.has_injected_message()

    def _timestamp(self) -> str:
        """Retorna timestamp formatado para exibicao."""
        return datetime.now().strftime("%H:%M:%S")

    def _injetar_memorias(self, texto_usuario: str) -> str:
        """Busca memorias relevantes e as injeta na mensagem do usuario."""
        if not self.memoria.enabled:
            return texto_usuario

        contexto_memoria = self.memoria.formatar_memorias_para_prompt(texto_usuario)

        if contexto_memoria:
            print(f"[{self._timestamp()}] Memorias encontradas!")
            logger.info("Memorias injetadas: %s", contexto_memoria[:100])
            return f"{contexto_memoria}\n\n{texto_usuario}"

        return texto_usuario

    async def processar_turno(self) -> Optional[str]:
        """Processa um turno completo do pipeline."""
        self.tracker.resetar()

        injected_msg = event_bus.pop_injected_message()
        if injected_msg:
            print(f"\n[{self._timestamp()}] Mensagem injetada via painel...")
            event_bus.set_state(NinaState.LISTENING)
            texto_usuario = injected_msg
            self.sintetizador.aquecer()
        else:
            print(f"\n[{self._timestamp()}] Aguardando fala...")
            event_bus.set_state(NinaState.LISTENING)
            audio = await asyncio.to_thread(
                self.microfone.gravar_com_vad, 30.0, self._deve_parar_de_ouvir
            )

            if audio is None:
                print(f"[{self._timestamp()}] Nenhuma fala detectada.")
                event_bus.set_state(NinaState.IDLE)
                return None

            self.sintetizador.aquecer()
            print(f"[{self._timestamp()}] Transcrevendo...")
            self.tracker.iniciar("STT")
            texto_usuario, _ = await asyncio.to_thread(
                self.transcritor.transcrever_array,
                audio,
                self.microfone.sample_rate,
            )
            self.tracker.finalizar("STT")

            if not texto_usuario.strip():
                print(f"[{self._timestamp()}] Audio vazio ou inaudivel.")
                event_bus.set_state(NinaState.IDLE)
                return None

        print(f'[{self._timestamp()}] Voce: "{texto_usuario}"')

        if event_bus.forced_topic:
            topico = event_bus.forced_topic
            print(f"[{self._timestamp()}] Injetando topico: {topico}")
            texto_usuario = f"[CONTEXTO PRIORITARIO OBRIGATORIO: {topico}]\n\n{texto_usuario}"
            event_bus._forced_topic = None

        print(f"[{self._timestamp()}] Buscando memorias...")
        texto_com_memoria = await asyncio.to_thread(
            self._injetar_memorias, texto_usuario
        )

        print(f"[{self._timestamp()}] Pensando...")
        event_bus.set_state(NinaState.THINKING)
        resposta = await self._responder(texto_com_memoria)

        print(f"[{self._timestamp()}] Salvando na memoria...")
        await asyncio.to_thread(self.memoria.save_conversation, texto_usuario, resposta)

        latencies = {
            "STT": self.tracker.obter_latencia("STT"),
            "LLM": self.tracker.obter_latencia("LLM"),
            "TTS": self.tracker.obter_latencia("TTS"),
        }
        event_bus.add_conversation(texto_usuario, resposta, latencies)

        event_bus.set_state(NinaState.IDLE)

        return resposta

    async def executar(self) -> None:
        """Executa o loop principal do pipeline."""
        mem_count = self.memoria.count() if self.memoria.enabled else 0

        print("\n" + "=" * 60)
        print("  Nina IA - Assistente de Voz")
        print("  Pipeline: STT -> Memoria -> LLM -> TTS")
        print(f"  Modelo: {self.llm.model}")
        print(f"  Memorias: {mem_count} salvas")
        print(f"  Ferramentas: {self.tools.registry.count()} ativas")
        print("  Pressione Ctrl+C para sair")
        print("=" * 60)

        try:
            if self.avatar_enabled and self.vtube:
                print(f"\n[{self._timestamp()}] Conectando ao VTube Studio...")
                await self.vtube.connect()

            aquecimento = asyncio.create_task(self.llm.aquecer())
            while True:
                try:
                    await self.processar_turno()
                except Exception as exc:
                    logger.error("Erro no turno do pipeline: %s", exc, exc_info=True)
                    print(f"\n[{self._timestamp()}] Erro no turno: {exc}")
                    event_bus.set_state(NinaState.ERROR)
                    await asyncio.sleep(1)
                    event_bus.set_state(NinaState.IDLE)

        finally:
            # Ctrl+C cancela esta tarefa; as threads de audio precisam do aviso.
            self.parar()
            if self.vtube:
                await self.vtube.disconnect()
            event_bus.set_state(NinaState.IDLE)

    def executar_sync(self) -> None:
        """Versao sincrona do loop principal."""
        asyncio.run(self.executar())
