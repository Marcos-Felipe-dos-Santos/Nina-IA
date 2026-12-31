"""Testes da personalidade, do aprendizado, da agenda e do desligamento."""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.persona import aprendiz
from core.persona.perfil import Perfil, chave
from core.tools import actions, energia
from core.tools.agenda import Agenda, frase_de_aviso


@pytest.fixture
def perfil(tmp_path):
    dono = tmp_path / "personalidade.yaml"
    dono.write_text('jeito: "Debochada."\ngostos:\n  time: "XV"\n', encoding="utf-8")
    return Perfil(dono, tmp_path / "perfil.json")


# ── Personalidade ─────────────────────────────────────────────


def test_nomes_parecidos_sao_o_mesmo_assunto():
    assert chave("Série favorita") == chave("serie") == chave("série preferida")
    assert chave("time de futebol") != chave("filme")


def test_gosto_inventado_fica_guardado_e_nao_muda(perfil, tmp_path):
    assert perfil.aprender_gosto("série favorita", "Dark")
    assert not perfil.aprender_gosto("Série preferida", "Lost")

    reaberto = Perfil(tmp_path / "personalidade.yaml", tmp_path / "perfil.json")
    assert "série favorita: Dark" in reaberto.para_prompt()
    assert "Lost" not in reaberto.para_prompt()


def test_usuario_pode_mudar_o_que_ela_inventou_mas_nao_o_arquivo(perfil):
    perfil.aprender_gosto("série", "Dark")
    assert perfil.aprender_gosto("série favorita", "Lost", pedido_do_usuario=True)
    assert not perfil.aprender_gosto("time", "Palmeiras", pedido_do_usuario=True)
    assert [g["escolha"] for g in perfil.gostos()] == ["XV", "Lost"]


def test_arquivo_do_dono_vale_na_hora_e_erro_nao_derruba(perfil, tmp_path):
    import os

    perfil.aprender_gosto("filme", "Matrix")
    dono = tmp_path / "personalidade.yaml"
    dono.write_text("gostos:\n  filme: Interestelar\n", encoding="utf-8")
    os.utime(dono, (1, 1))
    assert [g["escolha"] for g in perfil.gostos()] == ["Interestelar"]

    dono.write_text("gostos: [\n", encoding="utf-8")
    os.utime(dono, (2, 2))
    assert [g["escolha"] for g in perfil.gostos()] == ["Interestelar"]


def test_arquivo_publicado_e_valido():
    assert Perfil(aprendido="nao_existe.json").para_prompt().startswith("SUA PERSONALIDADE")


def test_perfil_danificado_e_preservado(tmp_path):
    (tmp_path / "perfil.json").write_bytes(b"\0" * 50)
    assert Perfil(tmp_path / "x.yaml", tmp_path / "perfil.json").fatos() == []
    assert (tmp_path / "perfil.danificado.json").exists()


def test_fatos_sao_atualizados_e_esquecidos(perfil):
    perfil.aprender_fato("O usuário mora em Campinas.")
    assert not perfil.aprender_fato("O usuário mora em Campinas")
    perfil.aprender_fato("O usuário mora em Santos.", substitui="O usuário mora em Campinas.")
    assert perfil.fatos() == ["O usuário mora em Santos."]
    assert perfil.esquecer("fato", "O usuário mora em Santos.")
    assert perfil.fatos() == []


def _pipeline(perfil, extrair):
    from core.pipeline import NinaPipeline

    p = object.__new__(NinaPipeline)
    p.perfil, p.memoria = perfil, MagicMock()
    p.llm = MagicMock(extrair_json=extrair)
    p._trocas, p._aprendizado, p._aprender_ja = [], None, asyncio.Event()
    return p


async def test_aprende_em_grupo_e_guarda_acontecimentos(perfil):
    achados = {
        "gostos_da_nina": [{"assunto": "série", "escolha": "Dark", "pedido_do_usuario": False}],
        "fatos_do_usuario": [{"fato": "O usuário se chama Marcos.", "substitui": ""}],
        "acontecimentos": ["O usuário foi promovido."],
    }
    p = _pipeline(perfil, AsyncMock(return_value=achados))
    for n in range(4):
        p._anotar(f"fala {n}", "ok")
    await asyncio.wait_for(p._aprendizado, 2)

    p.llm.extrair_json.assert_awaited_once()
    assert "fala 0" in p.llm.extrair_json.await_args.args[0]
    assert "Dark" in perfil.para_prompt() and "Marcos" in perfil.para_prompt()
    p.memoria.save_conversation.assert_called_once_with("fala 3", "ok", "O usuário foi promovido.")
    assert p._trocas == []


async def test_sem_modelo_a_conversa_nao_se_perde(perfil):
    p = _pipeline(perfil, AsyncMock(side_effect=RuntimeError("503")))
    p._anotar("Oi", "Olá")
    assert not await p._aprender()
    assert p._trocas == [("Oi", "Olá")]

    await p._concluir_aprendizado()
    p.memoria.save_conversation.assert_called_once_with("Oi", "Olá")


def test_memorias_sem_relacao_ficam_de_fora():
    from core.memory.manager import MemoryManager

    m = MemoryManager()
    m.search_memories_detailed = lambda q: [
        {"document": "perto", "distance": 0.5, "metadata": {"timestamp": "2026-12-30T10:00"}},
        {"document": "longe", "distance": 0.95, "metadata": {}},
    ]
    assert m.formatar_memorias_para_prompt("x") == "[Memórias relevantes]: (2026-12-30) perto"


# ── Agenda ────────────────────────────────────────────────────


def test_lembrete_vence_repete_e_sobrevive_ao_reinicio(tmp_path):
    arquivo, agora = tmp_path / "agenda.json", datetime(2027, 1, 10, 9, 0)
    agenda = Agenda(arquivo)
    agenda.agendar("tomar água", agora - timedelta(days=2), "diario")
    agenda.agendar("reunião", agora + timedelta(hours=1))

    reaberta = Agenda(arquivo)
    assert reaberta.tem_vencido(agora)
    (vencido,) = reaberta.retirar_vencidos(agora)
    assert "Passou da hora" in frase_de_aviso(vencido, agora)
    assert not reaberta.tem_vencido(agora)
    assert [i["texto"] for i in Agenda(arquivo).listar()] == ["reunião", "tomar água"]
    assert reaberta.listar()[1]["quando"] == "2027-01-11T09:00:00"


def test_ferramentas_de_lembrete(tmp_path, monkeypatch):
    agenda = Agenda(tmp_path / "a.json")
    monkeypatch.setattr(actions, "get_agenda", lambda: agenda)
    futuro = (datetime.now() + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
    assert "marcado" in actions.schedule_reminder("bolo", futuro)
    assert "já passou" in actions.schedule_reminder("bolo", "2020-01-01 10:00")
    assert "inválida" in actions.schedule_reminder("bolo", "amanhã")
    ha_pouco = (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M")
    assert "marcado" in actions.schedule_reminder("meia-noite", ha_pouco)
    assert "marcado" in actions.schedule_reminder("forno", in_minutes=20)
    forno = next(i for i in agenda.listar() if i["texto"] == "forno")
    assert timedelta(minutes=19) < datetime.fromisoformat(forno["quando"]) - datetime.now()
    assert not agenda.tem_vencido()
    for item in agenda.listar():
        if item["texto"] != "bolo":
            agenda.cancelar(item["id"])
    codigo = agenda.listar()[0]["id"]
    assert codigo in actions.list_reminders()
    assert "cancelado" in actions.cancel_reminder(codigo)
    assert agenda.listar() == []


# ── Desligar ──────────────────────────────────────────────────


@pytest.fixture
def executados(monkeypatch):
    feitos = []
    monkeypatch.setattr(energia, "_executar", feitos.append)
    monkeypatch.setattr(energia, "_ESPERA_MINIMA", 0.05)
    monkeypatch.setattr(energia.sys, "platform", "win32")
    energia.cancelar()
    yield feitos
    energia.cancelar()


async def test_desligar_exige_resposta_em_outra_fala(executados):
    energia.novo_turno()
    assert "AINDA NÃO" in actions.request_power_action("desligar")
    assert "não respondeu" in actions.confirm_power_action()
    await asyncio.sleep(0.15)
    assert executados == []

    energia.novo_turno()
    assert "Combinado" in actions.confirm_power_action()
    await asyncio.sleep(0.2)
    assert executados == ["desligar"]


async def test_desligar_expira_e_pode_ser_cancelado(executados):
    energia.novo_turno()
    actions.request_power_action("reiniciar")
    energia.novo_turno()
    energia.novo_turno()
    assert "expirou" in actions.confirm_power_action()

    actions.request_power_action("reiniciar")
    energia.novo_turno()
    actions.confirm_power_action()
    assert actions.cancel_power_action() == "Cancelado."
    await asyncio.sleep(0.15)
    assert executados == []


async def test_desistir_cancela_mesmo_se_o_modelo_nao_entender(executados):
    assert not energia.cancelar_se_pedido("não, cancela")
    energia.novo_turno()
    actions.request_power_action("desligar")
    energia.novo_turno()
    actions.confirm_power_action()
    assert not energia.cancelar_se_pedido("tá bom, valeu")
    assert energia.cancelar_se_pedido("Não, espera!")
    await asyncio.sleep(0.15)
    assert executados == []
