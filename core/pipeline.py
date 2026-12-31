"""
core.pipeline
=============
Pipeline principal da Nina IA.
Une STT -> Memoria -> LLM (com Tools) -> TTS em um loop continuo.
Emite eventos para o dashboard em tempo real.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from datetime import datetime
from typing import List, Optional, Tuple

from core.avatar.emotion import detect_emotion, separar_emocao
from core.avatar.vtube import VTubeController
from core.llm.client import NinaLLM
from core.memory.manager import get_memory_manager
from core.persona import aprendiz
from core.persona.perfil import get_perfil
from core.stt.microphone import MicrophoneCapture
from core.stt.transcriber import WhisperTranscriber
from core.tools import energia
from core.tools.agenda import frase_de_aviso, get_agenda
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

# A memória é organizada a cada tantas trocas, ou após esta pausa em segundos
_TROCAS_POR_VEZ = 4
_PAUSA_PARA_APRENDER = 25.0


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

        self.perfil = get_perfil()
        self.agenda = get_agenda()
        # Conversas à espera de serem organizadas na memória
        self._trocas: List[Tuple[str, str]] = []
        self._aprendizado: Optional[asyncio.Task] = None
        self._aprender_ja = asyncio.Event()

        self.llm.configurar_tools(self.tools.get_tools_for_gemini())
        self.llm.contexto_extra = self.perfil.para_prompt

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

    def _anotar(self, usuario: str, resposta: str) -> None:
        """Junta a troca às que esperam para ser organizadas na memória.

        Organizar em grupos gasta menos pedidos do plano gratuito do Gemini. A
        conversa em si continua no histórico do modelo enquanto isso.
        """
        self._trocas.append((usuario, resposta))
        if self._aprendizado is None or self._aprendizado.done():
            self._aprendizado = asyncio.create_task(self._aprender_depois())
        if len(self._trocas) >= _TROCAS_POR_VEZ:
            self._aprender_ja.set()

    async def _aprender_depois(self) -> None:
        """Espera juntar algumas trocas, ou uma pausa na conversa."""
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._aprender_ja.wait(), _PAUSA_PARA_APRENDER)
        self._aprender_ja.clear()
        await self._aprender()

    async def _aprender(self) -> bool:
        """Guarda gostos, fatos e acontecimentos das trocas anotadas.

        Se o modelo não responder, elas ficam para a próxima vez.
        """
        trocas = list(self._trocas)
        if not trocas:
            return True
        try:
            hoje = datetime.now().strftime("%d/%m/%Y")
            pedido = aprendiz.montar_pedido(self.perfil, trocas, hoje)
            achados = await self.llm.extrair_json(pedido, aprendiz.ESQUEMA)
            del self._trocas[: len(trocas)]
            for acontecimento in await asyncio.to_thread(aprendiz.guardar, self.perfil, achados):
                await asyncio.to_thread(
                    self.memoria.save_conversation, *trocas[-1], acontecimento
                )
            return True
        except Exception as exc:
            logger.warning("Memoria nao organizada agora, tento de novo depois: %r", exc)
            return False

    async def _concluir_aprendizado(self) -> None:
        """Ao encerrar, organiza o que faltou ou guarda a conversa como veio."""
        if self._aprendizado is not None:
            self._aprendizado.cancel()
            await asyncio.wait([self._aprendizado])
        if not self._trocas:
            return
        print("  Guardando o que foi conversado...")
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._aprender(), 5)
        for usuario, resposta in self._trocas:
            await asyncio.to_thread(self.memoria.save_conversation, usuario, resposta)
        self._trocas.clear()

    async def _avisar_lembretes(self) -> None:
        """Fala os lembretes que venceram."""
        for item in await asyncio.to_thread(self.agenda.retirar_vencidos):
            frase = frase_de_aviso(item)
            print(f"\n[{self._timestamp()}] ⏰ {frase}")
            event_bus.set_state(NinaState.SPEAKING)
            self.reprodutor.preparar()
            await self._mostrar_emocao("surpresa", frase)
            fala = await asyncio.to_thread(self._abrir_fala, frase)
            await asyncio.to_thread(self._tocar, fala)
        event_bus.set_state(NinaState.IDLE)

    async def processar_turno(self) -> Optional[str]:
        """Processa um turno completo do pipeline."""
        self.tracker.resetar()

        if self.agenda.tem_vencido():
            await self._avisar_lembretes()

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
                self.microfone.gravar_com_vad,
                30.0,
                self._deve_parar_de_ouvir,
                self.agenda.tem_vencido,
            )

            if audio is None:
                if self.agenda.tem_vencido():
                    return None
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
        energia.novo_turno()
        fala_do_usuario = texto_usuario
        if energia.cancelar_se_pedido(fala_do_usuario):
            print(f"[{self._timestamp()}] Desligamento cancelado.")
            texto_usuario = f"[O desligamento do computador acabou de ser cancelado.]\n\n{texto_usuario}"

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

        if self.memoria.enabled:
            self._anotar(fala_do_usuario, resposta)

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
            await self._concluir_aprendizado()
            if self.vtube:
                await self.vtube.disconnect()
            event_bus.set_state(NinaState.IDLE)

    def executar_sync(self) -> None:
        """Versao sincrona do loop principal."""
        asyncio.run(self.executar())
