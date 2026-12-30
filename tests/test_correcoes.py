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


def test_ctrl_c_encerra_o_pipeline():
    from core.pipeline import NinaPipeline

    pipeline = object.__new__(NinaPipeline)
    pipeline.__dict__.update(
        memoria=MagicMock(enabled=False), llm=MagicMock(), tools=MagicMock(),
        tracker=MagicMock(), sintetizador=MagicMock(), transcritor=MagicMock(),
        microfone=MagicMock(), vtube=None, avatar_enabled=False, _parar=threading.Event(),
    )

    def ouvir(_timeout, deve_parar):
        while not deve_parar():
            time.sleep(0.01)

    pipeline.microfone.gravar_com_vad = ouvir
    threading.Timer(0.5, lambda: signal.raise_signal(signal.SIGINT)).start()

    inicio = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        pipeline.executar_sync()
    assert time.perf_counter() - inicio < 5
    pipeline.sintetizador.parar.assert_called_once()


# ── LLM ───────────────────────────────────────────────────────


async def test_llm_usa_modelo_reserva_quando_o_principal_falha():
    from core.llm.client import NinaLLM

    llm = NinaLLM()
    llm.provider, llm.model = "gemini", "principal"
    llm.gemini_fallback_model, llm._client = "reserva", MagicMock()
    llm._tools = [print]
    llm._construir_config = MagicMock()
    usados = []

    async def responder(*_):
        usados.append(llm.model)
        if llm.model == "principal":
            raise RuntimeError("503")
        return "oi"

    llm._ask_com_tools = responder
    with patch("asyncio.sleep", AsyncMock()):
        assert await llm.ask("olá") == "oi"
    assert usados == ["principal", "reserva"]
    assert llm.model == "principal"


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
