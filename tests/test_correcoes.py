"""Testes de segurança do painel, encerramento, avatar e microfone."""

import asyncio
import signal
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core.avatar.emotion import detect_emotion
from core.avatar.vtube import VTubeController
from core.stt.microphone import MicrophoneCapture
from core.tools import actions
from core.tools.executor import ToolExecutor
from dashboard.api import create_app
from dashboard.events import event_bus

LOCAL = "http://127.0.0.1:8000"


@pytest.fixture
def painel():
    yield TestClient(create_app(), base_url=LOCAL)
    event_bus._injected_messages.clear()


# ── Painel ────────────────────────────────────────────────────


def test_painel_aceita_a_propria_pagina(painel):
    resposta = painel.post("/inject", json={"message": "oi"}, headers={"Origin": LOCAL})
    assert resposta.status_code == 200
    assert event_bus.pop_injected_message() == "oi"


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://site-malicioso.com"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1:9999"},
        {"Host": "site-malicioso.com"},
        {"Host": "192.168.0.10:8000"},
    ],
)
def test_painel_recusa_outros_sites(painel, headers):
    assert painel.post("/inject", json={"message": "x"}, headers=headers).status_code == 403
    assert painel.get("/memories", headers=headers).status_code == 403
    assert not event_bus.has_injected_message()


def test_websocket_recusa_outros_sites(painel):
    with pytest.raises(Exception):
        with painel.websocket_connect("/ws", headers={"Origin": "https://x.com"}) as ws:
            ws.receive_json()


# ── Ferramentas ───────────────────────────────────────────────


@pytest.mark.parametrize("nome", ["notepad & del x", "powershell -c ls", "C:/x.exe", ""])
def test_open_app_recusa_o_que_nao_esta_na_lista(nome):
    with patch("os.startfile", create=True) as abrir, patch("subprocess.Popen") as popen:
        assert "não está na lista" in actions.open_app(nome)
    abrir.assert_not_called()
    popen.assert_not_called()


def test_tools_mantem_assinatura_e_registram_no_painel():
    from google.genai import types

    funcoes = {f.__name__: f for f in ToolExecutor().get_tools_for_gemini()}
    declaracao = types.FunctionDeclaration.from_callable_with_api_option(
        callable=funcoes["open_app"], api_option="GEMINI_API"
    )
    assert "app_name" in str(declaracao)

    antes = len(event_bus.get_tool_log(50))
    funcoes["get_time_date"]()
    assert len(event_bus.get_tool_log(50)) == antes + 1


# ── Avatar ────────────────────────────────────────────────────


def test_emocao_reconhece_acentos():
    assert detect_emotion("Que incrível, ótimo!", {"alegria": ["incrivel", "otimo"]}) == "alegria"


def _avatar(hotkeys):
    avatar = VTubeController()
    avatar.connected = True
    avatar.expressions = {"alegria": "Feliz", "tristeza": "Triste", "neutro": "Limpar"}
    disparadas = []

    async def responder(msg):
        if msg["tipo"] == "lista":
            return {"data": {"availableHotkeys": [{"name": h, "hotkeyID": h} for h in hotkeys]}}
        disparadas.append(msg["id"])
        return {}

    avatar.vts = MagicMock()
    avatar.vts.request = AsyncMock(side_effect=responder)
    avatar.vts.vts_request.requestHotKeyList = lambda: {"tipo": "lista"}
    avatar.vts.vts_request.requestTriggerHotKey = lambda i: {"tipo": "disparo", "id": i}
    return avatar, disparadas


async def test_expressoes_nao_se_acumulam_nem_alternam():
    avatar, disparadas = _avatar(["Feliz", "Triste", "Limpar"])
    for emocao in ("alegria", "alegria", "tristeza", "neutro"):
        await avatar.trigger_expression(emocao)
    assert disparadas == ["Limpar", "Feliz", "Limpar", "Triste", "Limpar"]


async def test_sem_modelo_carregado_nao_dispara():
    avatar, disparadas = _avatar([])
    await asyncio.wait_for(avatar.trigger_expression("alegria"), 1)
    assert disparadas == []


# ── Microfone ─────────────────────────────────────────────────


class _StreamFalso:
    """Entrega frames numerados: o frame N contém o valor N."""

    def __init__(self):
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, total):
        self.n += 1
        return np.full((total, 1), self.n, dtype=np.float32), False


def _microfone(eventos):
    mic = MicrophoneCapture()
    mic._carregar_vad = lambda: None
    mic._abrir_stream = _StreamFalso
    contador = iter(range(1, 10_000))
    mic._vad_iterator = MagicMock(side_effect=lambda _: eventos.get(next(contador)))
    return mic


def test_microfone_preserva_o_comeco_da_fala():
    mic = _microfone({50: {"start": 0}, 60: {"end": 0}})
    frames = mic.gravar_com_vad().reshape(-1, mic.chunk_size)[:, 0]
    assert frames[0] < 45 and frames[-1] == 60
    assert np.all(np.diff(frames) == 1)


def test_microfone_para_quando_pedido_e_no_timeout():
    assert _microfone({}).gravar_com_vad(deve_parar=lambda: True) is None
    assert _microfone({}).gravar_com_vad(timeout_segundos=0.5) is None


# ── Encerramento ──────────────────────────────────────────────


def test_ctrl_c_encerra_o_pipeline(tmp_path):
    from core.pipeline import NinaPipeline
    from core.tools.agenda import Agenda

    pipeline = object.__new__(NinaPipeline)
    pipeline.__dict__.update(
        memoria=MagicMock(enabled=False), llm=MagicMock(aquecer=AsyncMock()), tools=MagicMock(),
        tracker=MagicMock(), sintetizador=MagicMock(), reprodutor=MagicMock(), transcritor=MagicMock(),
        microfone=MagicMock(), vtube=None, avatar_enabled=False, _parar=threading.Event(),
        agenda=Agenda(tmp_path / "agenda.json"), _trocas=[], _aprendizado=None,
    )

    def ouvir(_timeout, deve_parar, _parar_se_calado):
        while not deve_parar():
            time.sleep(0.01)

    pipeline.microfone.gravar_com_vad = ouvir
    threading.Timer(0.5, lambda: signal.raise_signal(signal.SIGINT)).start()

    inicio = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        pipeline.executar_sync()
    assert time.perf_counter() - inicio < 5
    pipeline.reprodutor.parar.assert_called_once()


# ── LLM ───────────────────────────────────────────────────────


def _chunk(texto=None, ferramenta=None):
    from google.genai import types

    parte = types.Part(text=texto)
    if ferramenta:
        parte = types.Part.from_function_call(name=ferramenta, args={})
    conteudo = types.Content(role="model", parts=[parte])
    return types.GenerateContentResponse(candidates=[types.Candidate(content=conteudo)])


def _llm(respostas):
    """LLM falso: cada pedido consome (atraso, erro ou lista de trechos)."""
    from core.llm.client import NinaLLM

    llm = NinaLLM()
    llm.provider, llm.model, llm.gemini_fallback_model = "gemini", "principal", "reserva"
    llm.hedge_seconds = 0.05
    llm.pedidos = []

    async def abrir(modelo, contents, config):
        llm.pedidos.append(modelo)
        atraso, resposta = respostas.pop(0)
        await asyncio.sleep(atraso)
        if isinstance(resposta, Exception):
            raise resposta

        async def resto():
            for chunk in resposta[1:]:
                yield chunk

        return resposta[0], resto()

    llm._abrir_fluxo = abrir
    return llm


async def test_llm_usa_so_um_pedido_quando_responde_rapido():
    llm = _llm([(0, [_chunk("o"), _chunk("i")])])
    assert await llm.ask("olá") == "oi"
    assert llm.pedidos == ["principal"]
    assert [m["content"] for m in llm.historico] == ["olá", "oi"]


async def test_llm_usa_o_pedido_mais_rapido():
    llm = _llm([(5, [_chunk("lento")]), (0, [_chunk("rápido")])])
    inicio = time.perf_counter()
    assert await llm.ask("olá") == "rápido"
    assert time.perf_counter() - inicio < 1
    assert llm.pedidos == ["principal", "reserva"]


async def test_llm_tenta_o_reserva_quando_o_principal_falha():
    llm = _llm([(0, RuntimeError("503")), (0, [_chunk("oi")])])
    assert await llm.ask("olá") == "oi"

    llm = _llm([(0, RuntimeError("503"))] * 3)
    with pytest.raises(RuntimeError, match="tentativas falharam"):
        await llm.ask("olá")


async def test_ferramenta_roda_uma_vez_mesmo_com_dois_pedidos():
    execucoes = []

    def abrir_app():
        """Abre."""
        execucoes.append(1)
        return "aberto"

    llm = _llm([
        (0.1, [_chunk(ferramenta="abrir_app")]),
        (0.06, [_chunk(ferramenta="abrir_app")]),
        (0, [_chunk("Pronto!")]),
    ])
    llm.configurar_tools([abrir_app])
    assert await llm.ask("abra") == "Pronto!"
    assert execucoes == [1]


# ── Voz por frases ────────────────────────────────────────────


async def test_resposta_e_dividida_em_frases_conforme_chega():
    from core.tts.fala import dividir_em_frases

    async def trechos():
        for trecho in ("[alegria] Que", " bom te ver! São 15:30", ".5 agora. Certo?"):
            yield trecho

    frases = [f async for f in dividir_em_frases(trechos())]
    assert frases == ["[alegria] Que bom te ver!", "São 15:30.5 agora.", "Certo?"]


async def test_nina_comeca_a_falar_antes_do_fim_da_resposta():
    from core.pipeline import NinaPipeline
    from core.utils.latency import LatencyTracker

    eventos = []

    async def conversar(_):
        yield "[tristeza] Primeira frase da resposta. "
        await asyncio.sleep(0.4)
        eventos.append("fim do texto")
        yield "Segunda frase da resposta."

    def gerar(texto):
        time.sleep(0.1 if "Primeira" in texto else 0)
        eventos.append(texto)
        return MagicMock()

    pipeline = object.__new__(NinaPipeline)
    pipeline.__dict__.update(
        config={"avatar": {"expressions": {"tristeza": "x"}}}, tts_provider="edge",
        llm=MagicMock(conversar=conversar), tracker=LatencyTracker(), _parar=threading.Event(),
        vtube=MagicMock(connected=True, trigger_expression=AsyncMock()),
        sintetizador=MagicMock(abrir_fala=gerar), reprodutor=MagicMock(),
    )
    pipeline.reprodutor.tocar.side_effect = lambda *_: eventos.append("tocou")

    resposta = await pipeline._responder("oi")
    assert resposta == "Primeira frase da resposta. Segunda frase da resposta."
    assert eventos == [
        "Primeira frase da resposta.", "tocou", "fim do texto",
        "Segunda frase da resposta.", "tocou",
    ]
    pipeline.vtube.trigger_expression.assert_awaited_once_with("tristeza")


def test_fala_chega_em_blocos_sem_o_silencio_das_pontas():
    from core.tts.fala import Fala

    liberar = threading.Event()

    def blocos():
        yield np.zeros(24000, np.float32)
        yield np.full(2400, 0.5, np.float32)
        yield np.zeros(1200, np.float32)
        liberar.wait(5)
        yield np.full(2400, 0.5, np.float32)
        yield np.zeros(24000, np.float32)

    fala = Fala(blocos(), 24000)
    fala.esperar_inicio()  # não depende do resto da frase
    liberar.set()
    audio = np.concatenate(list(fala))
    assert len(audio) == 2400 + 1200 + 2400 + 4800


def test_fala_repassa_erro_antes_do_primeiro_bloco():
    from core.tts.fala import Fala

    def falhar():
        raise RuntimeError("sem internet")
        yield

    with pytest.raises(RuntimeError, match="sem internet"):
        Fala(falhar(), 24000).esperar_inicio()


# ── Memória ───────────────────────────────────────────────────


def test_consultar_memorias_antes_da_primeira_conversa(tmp_path):
    from core.memory.manager import MemoryManager

    def novo():
        memoria = MemoryManager()
        memoria.persist_directory = str(tmp_path / "memoria")
        return memoria

    memoria = novo()
    assert memoria.count() == 0
    memoria.save_conversation("Gosto de azul", "Anotado")

    reaberta = novo()
    assert reaberta.count() == 1
    assert reaberta.search_memories("cor favorita")


# ── Rosto ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("[alegria] Oi, tudo bem?", ("alegria", "Oi, tudo bem?")),
        ("[Surpresa]Nossa! [raiva]", ("surpresa", "Nossa!")),
        ("Sem marcação [1]", (None, "Sem marcação [1]")),
        ("", (None, "")),
    ],
)
def test_emocao_marcada_pelo_modelo_nao_e_falada(texto, esperado):
    from core.avatar.emotion import separar_emocao

    assert separar_emocao(texto, ["alegria", "surpresa", "raiva", "neutro"]) == esperado


def test_boca_abre_com_a_voz_e_fecha_no_silencio():
    from core.avatar.face import Rosto, calcular_niveis

    taxa = 24000
    voz = 0.3 * np.sin(np.arange(taxa) * 2 * np.pi * 200 / taxa)
    niveis = calcular_niveis(np.concatenate([voz, np.zeros(taxa)]), taxa)
    rosto = Rosto()
    rosto.iniciar_fala(niveis, inicio=100.0)

    quadros = [rosto.quadro(99.5 + i / 30)["MouthOpen"] for i in range(90)]
    assert max(quadros[:14]) == 0
    assert min(quadros[20:44]) > 0.6
    assert max(quadros[55:]) < 0.05
    assert calcular_niveis(np.zeros(taxa), taxa).max() == 0


def test_rosto_muda_com_a_emocao():
    from core.avatar.face import Rosto

    sorrisos = {}
    for emocao in ("alegria", "tristeza"):
        rosto = Rosto()
        rosto.emocao = emocao
        for i in range(60):
            quadro = rosto.quadro(i / 30)
        sorrisos[emocao] = quadro["MouthSmile"]
    assert sorrisos["alegria"] > 0.8 and sorrisos["tristeza"] < 0.1


async def test_fim_da_fala_anterior_nao_apaga_a_emocao_nova():
    avatar, disparadas = _avatar(["Feliz", "Triste", "Limpar"])
    avatar.vts.vts_request.requestSetMultiParameterValue = (
        lambda *_, **__: {"tipo": "lista"}
    )
    await avatar.trigger_expression("alegria")
    avatar.iniciar_fala(np.ones(3), time.monotonic() - 2.4)
    await avatar.trigger_expression("tristeza")

    animacao = asyncio.create_task(avatar._animar())
    await asyncio.sleep(0.5)
    animacao.cancel()
    assert disparadas[-1] == "Triste"


# ── Janela flutuante ──────────────────────────────────────────


def test_janela_recorta_o_avatar_e_deixa_os_cliques_passarem(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from core.avatar import janela as modulo

    monkeypatch.setattr(modulo, "_ARQUIVO_POSICAO", tmp_path / "janela.json")
    app = QApplication.instance() or QApplication([])
    janela = modulo.JanelaAvatar()
    quadro = np.zeros((1080, 1920, 4), np.uint8)
    quadro[200:1000, 800:1200] = 255
    janela.mostrar_quadro(quadro)

    assert janela.width() < janela.height() == janela._altura
    transparente = Qt.WindowType.WindowTransparentForInput
    assert janela.windowFlags() & transparente
    janela.alternar_modo()
    assert not janela.windowFlags() & transparente
    janela.alternar_modo()
    assert janela.windowFlags() & transparente

    janela.mostrar_quadro(np.zeros_like(quadro))
    assert janela._imagem is None
    assert modulo.interpretar_atalho("Ctrl+Alt+N") == (3, ord("N"))
    app.processEvents()


# ── Canal de voz ──────────────────────────────────────────────


async def test_voz_volta_ao_caminho_normal_se_o_canal_falhar(monkeypatch):
    from core.tts import edge_canal

    async def falhar():
        raise ConnectionError("recusado")

    async def fluxo():
        yield {"type": "SentenceBoundary"}
        yield {"type": "audio", "data": b"mp3"}

    monkeypatch.setattr(edge_canal, "_abrir", falhar)
    canais = edge_canal.CanaisEdge()

    async def usar():
        return [b async for b in canais.sintetizar(MagicMock(stream=fluxo))]

    futuro = asyncio.run_coroutine_threadsafe(usar(), canais.loop)
    assert await asyncio.wrap_future(futuro) == [b"mp3"]
    canais.loop.call_soon_threadsafe(canais.loop.stop)
