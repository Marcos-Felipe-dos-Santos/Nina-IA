"""
core.tts.edge_canal
===================
Canais do Edge TTS abertos com antecedência. Abrir um canal leva cerca de meio
segundo, mais do que sintetizar a frase; por isso um fica sempre à espera.
"""

import asyncio
import logging
import threading
import time
from typing import AsyncIterator, Optional, Tuple

import aiohttp
import edge_tts

logger = logging.getLogger(__name__)

# O servidor fecha canais parados; depois disto, um novo é aberto
_VALIDADE_SEGUNDOS = 20.0
_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=10)


class CanaisEdge:
    """Mantém um canal pronto e sintetiza com ele, em um loop próprio."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._pronto: Optional[Tuple[asyncio.Task, float]] = None
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def aquecer(self) -> None:
        """Garante um canal pronto, sem esperar. Pode vir de qualquer thread."""
        self.loop.call_soon_threadsafe(self._preparar)

    def _preparar(self) -> None:
        if self._pronto is not None:
            tarefa, criado = self._pronto
            falhou = tarefa.done() and (tarefa.cancelled() or tarefa.exception() is not None)
            if not falhou and time.monotonic() - criado < _VALIDADE_SEGUNDOS:
                return
            self.loop.create_task(_fechar(tarefa))
        self._pronto = (self.loop.create_task(_abrir()), time.monotonic())

    async def sintetizar(self, pedido: edge_tts.Communicate) -> AsyncIterator[bytes]:
        """Entrega o MP3 em blocos; volta ao caminho normal se o canal falhar."""
        self._preparar()
        tarefa, _ = self._pronto
        self._pronto = None
        self._preparar()  # já deixa outro para a próxima frase

        recebeu = False
        try:
            async for bloco in _usar(await tarefa, pedido):
                recebeu = True
                yield bloco
            if recebeu:
                return
        except Exception as erro:
            if recebeu:
                raise
            logger.debug("Canal do Edge falhou: %r", erro)
        finally:
            self.loop.create_task(_fechar(tarefa))

        async for item in pedido.stream():
            if item["type"] == "audio":
                yield item["data"]


async def _abrir() -> Tuple[aiohttp.ClientSession, aiohttp.ClientWebSocketResponse]:
    from edge_tts.communicate import DRM, SEC_MS_GEC_VERSION, SSL_CTX, WSS_HEADERS, WSS_URL
    from edge_tts.communicate import connect_id

    sessao = aiohttp.ClientSession(trust_env=True, timeout=_TIMEOUT)
    try:
        canal = await sessao.ws_connect(
            f"{WSS_URL}&ConnectionId={connect_id()}"
            f"&Sec-MS-GEC={DRM.generate_sec_ms_gec()}"
            f"&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}",
            compress=15,
            headers=DRM.headers_with_muid(WSS_HEADERS),
            ssl=SSL_CTX,
        )
        return sessao, canal
    except BaseException:
        await sessao.close()
        raise


async def _fechar(tarefa: asyncio.Task) -> None:
    try:
        sessao, canal = await tarefa
        await canal.close()
        await sessao.close()
    except Exception:
        pass


async def _usar(aberto, pedido: edge_tts.Communicate) -> AsyncIterator[bytes]:
    """Envia a frase pelo canal aberto e lê o áudio até o fim."""
    from edge_tts.communicate import connect_id, date_to_string, mkssml, ssml_headers_plus_data

    _, canal = aberto
    await canal.send_str(
        f"X-Timestamp:{date_to_string()}\r\n"
        "Content-Type:application/json; charset=utf-8\r\n"
        "Path:speech.config\r\n\r\n"
        '{"context":{"synthesis":{"audio":{"metadataoptions":{'
        '"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"false"},'
        '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
    )
    for texto in pedido.texts:
        await canal.send_str(
            ssml_headers_plus_data(connect_id(), date_to_string(), mkssml(pedido.tts_config, texto))
        )
        while True:
            mensagem = await canal.receive()
            if mensagem.type == aiohttp.WSMsgType.BINARY:
                # Dois bytes com o tamanho do cabeçalho, o cabeçalho e o áudio
                tamanho = int.from_bytes(mensagem.data[:2], "big")
                if b"Path:audio" in mensagem.data[: tamanho + 2]:
                    yield mensagem.data[tamanho + 2 :]
            elif mensagem.type == aiohttp.WSMsgType.TEXT:
                if "Path:turn.end" in mensagem.data:
                    break
            else:
                raise ConnectionError(f"canal encerrado: {mensagem.type}")
