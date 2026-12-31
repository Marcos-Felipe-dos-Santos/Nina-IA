"""Testes da conversa natural: chamar pelo nome, interromper e ignorar o eco."""

import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from core.stt import atencao
from core.stt.eco import CanceladorDeEco
from core.stt.microphone import MicrophoneCapture

DITO = "Ai, que delícia! Eu amo coxinha com recheio cremoso, para ser sincera."


@pytest.mark.parametrize("fala", ["Nina, que horas são?", "Ô mina, abre o Spotify", "Onina!", "me ajuda, Nina"])
def test_reconhece_o_nome(fala):
    assert atencao.chamou(fala)


@pytest.mark.parametrize("fala", ["Você viu a menina?", "Vou na esquina", "tem uma mina ali", ""])
def test_nao_confunde_o_nome(fala):
    assert not atencao.chamou(fala)


def test_so_o_nome():
    assert atencao.so_chamou("Ei, Nina!")
    assert not atencao.so_chamou("Nina, abre o Chrome")


@pytest.mark.parametrize(
    "fala", ["Nina", "Espera!", "Para, para", "Não é isso", "Deixa eu te contar outra coisa"]
)
def test_o_que_interrompe(fala):
    assert atencao.interrompe(fala, DITO)


@pytest.mark.parametrize(
    "fala", ["", "Aham", "Ah, legal", "que delícia, eu amo", "amo cochinha com recheio cremoso", "para ser sincera"]
)
def test_o_que_nao_interrompe(fala):
    assert not atencao.interrompe(fala, DITO)


def test_so_com_nome_ignora_a_tv():
    assert not atencao.interrompe("O governo anunciou hoje novas medidas", DITO, so_com_nome=True)
    assert atencao.interrompe("Nina, para", DITO, so_com_nome=True)


def test_so_mandou_parar():
    assert atencao.so_mandou_parar("Nina, chega!")
    assert not atencao.so_mandou_parar("Para, me fala do tempo")


def test_cancelador_tira_a_voz_da_nina():
    aleatorio = np.random.default_rng(0)
    envelope = np.repeat(aleatorio.uniform(0, 0.3, 60), 1600)
    voz = (aleatorio.normal(0, 0.3, len(envelope)) * envelope).astype(np.float32)
    captado = np.concatenate([np.zeros(3200), voz])[: len(voz)].astype(np.float32) * 0.5

    eco, saida = CanceladorDeEco(), []
    if eco._apm is None:
        pytest.skip("livekit não instalado")
    for i in range(0, len(voz) - 512, 512):
        eco.tocar(voz[i : i + 512], 16000)
        saida.append(eco.limpar(eco.capturar(captado[i : i + 512])))
    metade = len(voz) // 2
    assert np.std(np.concatenate(saida)[metade:]) < np.std(captado[metade:]) / 10


def _microfone(eventos):
    mic = MicrophoneCapture()
    mic._carregar_vad = lambda: None
    numeros = iter(range(1, 10_000))
    mic._proximo_quadro = lambda: np.full(mic.chunk_size, next(numeros), dtype=np.float32)
    contador = iter(range(1, 10_000))
    mic._vad_iterator = MagicMock(side_effect=lambda _: eventos.get(next(contador)))
    return mic


def test_fala_recusada_e_descartada_e_a_seguinte_vale():
    mic = _microfone({10: {"start": 0}, 20: {"end": 0}, 60: {"start": 0}, 70: {"end": 0}})
    avaliadas = []

    def aceitar(audio):
        avaliadas.append(audio)
        return audio[0] > 30

    audio = mic.gravar_com_vad(float("inf"), aceitar=aceitar)
    assert len(avaliadas) >= 2
    assert audio[0] > 40 and audio[-1] == 70


# ── Turnos ────────────────────────────────────────────────────


def _pipeline(respostas, falas):
    """Pipeline com voz, modelo e microfone falsos; falas são textos na ordem."""
    from core.pipeline import NinaPipeline
    from core.tts.fala import Reprodutor

    p = NinaPipeline()
    p.vtube, p.avatar_enabled, p.memoria = None, False, MagicMock(enabled=False)
    p.agenda = MagicMock(tem_vencido=lambda: False)
    p.sintetizador, p.reprodutor = MagicMock(), Reprodutor()
    p.recebidos, p.ditos = [], []

    async def conversar(prompt):
        p.recebidos.append(prompt)
        yield respostas.pop(0)

    p.llm = MagicMock(conversar=conversar)
    p._abrir_fala = lambda texto: texto

    def tocar(texto):
        p.ditos.append(texto)
        p.reprodutor._parar.wait(0.3)

    p._tocar = tocar
    p.transcritor = MagicMock(transcrever_array=lambda audio, _: (audio.item(), 0))

    class Fala(np.ndarray):
        pass

    def gravar(_t, deve_parar=None, calado=None, aceitar=None):
        while falas:
            durante, texto = falas[0]
            if durante and aceitar is None:
                return None
            if not durante and aceitar is not None:
                break
            falas.pop(0)
            audio = np.array([texto], dtype=object)
            if aceitar is None or aceitar(audio):
                return audio
        while calado is not None and not calado():
            time.sleep(0.01)
        return None

    p.microfone.gravar_com_vad = gravar
    return p


async def test_ignora_ate_ser_chamada_e_depois_dispensa_o_nome():
    falas = [(False, "Vou comprar pão"), (False, "Nina, tudo bem?"), (False, "E você, gosta de pão?")]
    p = _pipeline(["Tudo ótimo por aqui!", "Adoro pão quentinho!"], falas)
    assert await p.processar_turno() is None
    assert p.recebidos == []
    assert await p.processar_turno() == "Tudo ótimo por aqui!"
    assert p.recebidos == ["Nina, tudo bem?"]
    assert await p.processar_turno() == "Adoro pão quentinho!"
    assert "[ignorar]" in p.recebidos[1]

    p._atenta_ate = 0
    falas.append((False, "Vou sair agora"))
    assert await p.processar_turno() is None
    assert len(p.recebidos) == 2


async def test_fala_com_outra_pessoa_e_ignorada_pelo_modelo():
    p = _pipeline(["[ignorar]"], [(False, "Mãe, já vou descer")])
    p._atenta_ate = time.monotonic() + 20
    assert await p.processar_turno() is None
    assert p.ditos == []


async def test_interrupcao_corta_a_voz_e_vira_o_proximo_pedido():
    falas = [(False, "Nina, me conta uma história"), (True, "Espera, muda de assunto")]
    p = _pipeline(["Era uma vez uma coxinha muito feliz.", "Tá bom, sobre o quê?"], falas)
    await p.processar_turno()
    p.llm.registrar_interrupcao.assert_called_once()
    assert await p.processar_turno() == "Tá bom, sobre o quê?"
    assert "Espera, muda de assunto" in p.recebidos[1]


async def test_mandar_parar_nao_gera_resposta():
    falas = [(False, "Nina, me conta uma história"), (True, "Nina, chega!")]
    p = _pipeline(["Era uma vez uma coxinha muito feliz."], falas)
    await p.processar_turno()
    assert await p.processar_turno() is None
    assert len(p.recebidos) == 1


async def test_so_o_nome_recebe_um_oi_sem_gastar_o_modelo():
    p = _pipeline([], [(False, "Nina?")])
    assert await p.processar_turno() is None
    assert len(p.ditos) == 1 and p.recebidos == []
    assert p._atenta_ate > time.monotonic()


async def test_encerrar_durante_um_aviso_nao_e_engolido():
    p = _pipeline([], [])
    tarefa = asyncio.create_task(p._ouvindo(p._falar("Lembrete importante.", "surpresa")))
    await asyncio.sleep(0.1)
    p.parar()
    tarefa.cancel()
    with pytest.raises(asyncio.CancelledError):
        await tarefa
