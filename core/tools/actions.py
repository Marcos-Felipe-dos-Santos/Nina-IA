"""
core.tools.actions
==================
Implementação das ferramentas (tools) que a Nina pode executar.
Cada função é auto-documentada com docstrings e type hints
para que o Gemini entenda quando e como usá-la.
"""

import logging
import os
import subprocess
import sys
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

from core.tools import energia
from core.tools.agenda import get_agenda
from core.utils.config_loader import carregar_config

logger = logging.getLogger(__name__)

# Diretório base para notas
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_NOTES_DIR = _PROJECT_ROOT / "data" / "notes"


# Aplicativos que a Nina pode abrir. Nenhum nome é repassado ao terminal:
# o que não estiver aqui ou em tools.apps (config.yaml) é recusado.
_APPS = {
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "navegador": "https://www.google.com",
    "browser": "https://www.google.com",
    "chrome": "chrome",
    "google chrome": "chrome",
    "firefox": "firefox",
    "edge": "msedge",
    "notepad": "notepad",
    "bloco de notas": "notepad",
    "calculadora": "calc",
    "calculator": "calc",
    "explorer": "explorer",
    "explorador": "explorer",
    "terminal": "wt",
    "cmd": "cmd",
    "powershell": "powershell",
    "spotify": "spotify:",
    "paint": "mspaint",
}


def open_app(app_name: str) -> str:
    """Abre um aplicativo no computador pelo nome.

    Args:
        app_name: Nome do aplicativo a abrir, por exemplo:
                  'vscode', 'navegador', 'chrome', 'notepad',
                  'calculadora', 'explorer', 'terminal'.

    Returns:
        Mensagem confirmando se o aplicativo foi aberto ou se houve erro.
    """
    extras = carregar_config().get("tools", {}).get("apps") or {}
    apps = {**_APPS, **{str(nome).lower(): alvo for nome, alvo in extras.items()}}

    alvo = apps.get(app_name.strip().lower())
    if alvo is None:
        logger.warning(f"Aplicativo fora da lista permitida: '{app_name}'")
        return (
            f"Não posso abrir '{app_name}' porque ele não está na lista de "
            f"aplicativos permitidos. Disponíveis: {', '.join(sorted(apps))}."
        )

    try:
        if sys.platform == "win32":
            os.startfile(alvo)
        elif "://" in alvo:
            webbrowser.open(alvo)
        else:
            subprocess.Popen(
                [alvo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )

        logger.info(f"Aplicativo '{app_name}' aberto com sucesso.")
        return f"Aplicativo '{app_name}' aberto com sucesso."

    except Exception as e:
        logger.error(f"Erro ao abrir '{app_name}': {e}")
        return f"Erro ao abrir '{app_name}': {e}"


def web_search(query: str) -> str:
    """Busca na internet usando DuckDuckGo e retorna os 3 primeiros resultados.

    Args:
        query: Termo de busca, por exemplo: 'clima em São Paulo hoje'.

    Returns:
        Texto com os 3 primeiros resultados formatados com título, link e resumo.
    """
    try:
        from ddgs import DDGS

        logger.info(f"Buscando na web: '{query}'")

        with DDGS() as ddgs:
            resultados = list(ddgs.text(query, max_results=3))

        if not resultados:
            return f"Nenhum resultado encontrado para: '{query}'"

        texto = f"Resultados para '{query}':\n\n"
        for i, r in enumerate(resultados, 1):
            titulo = r.get("title", "Sem título")
            link = r.get("href", "")
            resumo = r.get("body", "Sem descrição")
            texto += f"{i}. {titulo}\n   {link}\n   {resumo}\n\n"

        logger.info(f"Busca concluída: {len(resultados)} resultados.")
        return texto.strip()

    except Exception as e:
        logger.error(f"Erro na busca web: {e}")
        return f"Erro ao buscar na web: {e}"


def create_note(title: str, content: str) -> str:
    """Cria uma nota de texto salva em arquivo no disco.

    Args:
        title: Título da nota (será usado como nome do arquivo).
        content: Conteúdo da nota.

    Returns:
        Mensagem confirmando a criação da nota com o caminho do arquivo.
    """
    try:
        # Garantir que o diretório existe
        _NOTES_DIR.mkdir(parents=True, exist_ok=True)

        # Sanitizar título para nome de arquivo
        nome_seguro = "".join(
            c if c.isalnum() or c in " _-" else "_" for c in title
        ).strip()
        nome_seguro = nome_seguro.replace(" ", "_")

        # Adicionar timestamp para evitar duplicatas
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_arquivo = f"{nome_seguro}_{timestamp}.txt"

        caminho = _NOTES_DIR / nome_arquivo

        # Escrever conteúdo
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(f"# {title}\n")
            f.write(f"# Criado em: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
            f.write(f"# ---\n\n")
            f.write(content)

        logger.info(f"Nota criada: {caminho}")
        return f"Nota '{title}' criada com sucesso em: {caminho}"

    except Exception as e:
        logger.error(f"Erro ao criar nota: {e}")
        return f"Erro ao criar nota: {e}"


def get_time_date() -> str:
    """Retorna a hora e data atual formatada em português do Brasil.

    Returns:
        String com a data e hora atual, por exemplo:
        'Agora são 14:30 de quarta-feira, 16 de abril de 2025.'
    """
    agora = datetime.now()

    # Nomes dos dias da semana em português
    dias_semana = [
        "segunda-feira", "terça-feira", "quarta-feira",
        "quinta-feira", "sexta-feira", "sábado", "domingo",
    ]

    # Nomes dos meses em português
    meses = [
        "janeiro", "fevereiro", "março", "abril", "maio", "junho",
        "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
    ]

    dia_semana = dias_semana[agora.weekday()]
    mes = meses[agora.month - 1]

    resultado = (
        f"Agora são {agora.strftime('%H:%M')} de {dia_semana}, "
        f"{agora.day} de {mes} de {agora.year}."
    )

    logger.info(f"Data/hora consultada: {resultado}")
    return resultado


def list_notes() -> str:
    """Lista todas as notas salvas no diretório de notas.

    Returns:
        Texto com a lista de notas encontradas, incluindo nome e data,
        ou mensagem informando que não há notas.
    """
    try:
        if not _NOTES_DIR.exists():
            return "Nenhuma nota encontrada. O diretório de notas ainda não foi criado."

        arquivos = sorted(_NOTES_DIR.glob("*.txt"))

        if not arquivos:
            return "Nenhuma nota encontrada."

        texto = f"Notas salvas ({len(arquivos)}):\n\n"
        for i, arq in enumerate(arquivos, 1):
            # Obter data de modificação
            mod_time = datetime.fromtimestamp(arq.stat().st_mtime)
            data_fmt = mod_time.strftime("%d/%m/%Y %H:%M")

            # Ler primeira linha para pegar o título
            try:
                with open(arq, "r", encoding="utf-8") as f:
                    primeira_linha = f.readline().strip().lstrip("# ")
            except Exception:
                primeira_linha = arq.stem

            texto += f"{i}. {primeira_linha} ({data_fmt})\n"
            texto += f"   Arquivo: {arq.name}\n\n"

        logger.info(f"Listadas {len(arquivos)} notas.")
        return texto.strip()

    except Exception as e:
        logger.error(f"Erro ao listar notas: {e}")
        return f"Erro ao listar notas: {e}"


def schedule_reminder(
    text: str, when: str = "", in_minutes: int = 0, repeat: str = "nunca"
) -> str:
    """Agenda um lembrete, que a Nina fala em voz alta na hora marcada.

    Args:
        text: O que lembrar, escrito para o usuário ouvir, por exemplo:
              'tirar o bolo do forno'.
        when: Data e hora local no formato 'AAAA-MM-DD HH:MM', quando o usuário
              disser um horário ou um dia.
        in_minutes: Daqui a quantos minutos, quando o usuário disser 'daqui a
              10 minutos' ou 'em duas horas'. Nesse caso deixe when vazio.
        repeat: 'nunca', 'diario' ou 'semanal'.

    Returns:
        Confirmação com a data marcada, ou o motivo de não ter agendado.
    """
    agora = datetime.now()
    if in_minutes > 0:
        quando = agora + timedelta(minutes=in_minutes)
    else:
        try:
            quando = datetime.fromisoformat(when.strip()).replace(tzinfo=None)
        except ValueError:
            return "NÃO AGENDADO: data inválida. Use o formato AAAA-MM-DD HH:MM."
        # "Meia-noite e dez" dito às 23h50 costuma vir com a data de hoje
        if agora - timedelta(days=1) < quando < agora - timedelta(minutes=1):
            quando += timedelta(days=1)
    if repeat not in ("nunca", "diario", "semanal"):
        return "NÃO AGENDADO: repetição inválida. Use 'nunca', 'diario' ou 'semanal'."
    if not text.strip():
        return "NÃO AGENDADO: falta dizer o que lembrar."
    if quando < agora - timedelta(minutes=1):
        return f"NÃO AGENDADO: {quando:%d/%m/%Y %H:%M} já passou. Confira a data com o usuário."

    get_agenda().agendar(text, quando, repeat)
    repeticao = {"diario": ", todo dia", "semanal": ", toda semana"}.get(repeat, "")
    return f"Lembrete marcado para {quando:%d/%m/%Y às %H:%M}{repeticao}: {text}"


def list_reminders() -> str:
    """Lista os lembretes marcados, com o código de cada um.

    Returns:
        Texto com os lembretes, ou aviso de que não há nenhum.
    """
    itens = get_agenda().listar()
    if not itens:
        return "Nenhum lembrete marcado."
    return "\n".join(
        f"[{i['id']}] {datetime.fromisoformat(i['quando']):%d/%m/%Y %H:%M}: {i['texto']}"
        + ("" if i["repetir"] == "nunca" else f" ({i['repetir']})")
        for i in itens
    )


def cancel_reminder(reminder_id: str) -> str:
    """Cancela um lembrete.

    Args:
        reminder_id: Código do lembrete, obtido com list_reminders.

    Returns:
        Confirmação, ou aviso de que o código não existe.
    """
    item = get_agenda().cancelar(reminder_id.strip().strip("[]"))
    if item is None:
        return "Não achei esse lembrete. Use list_reminders para ver os códigos."
    return f"Lembrete cancelado: {item['texto']}"


def request_power_action(action: str, minutes: int = 0) -> str:
    """Pede para desligar ou reiniciar o computador. Não executa: depois de
    chamar, pergunte ao usuário se ele confirma e espere a resposta.

    Args:
        action: 'desligar' ou 'reiniciar'.
        minutes: Daqui a quantos minutos. Use 0 para agora.

    Returns:
        A pergunta de confirmação a fazer.
    """
    return energia.pedir(action.strip().lower(), minutes)


def confirm_power_action() -> str:
    """Confirma o desligamento ou reinício pedido antes. Use só se o usuário
    acabou de responder que sim.

    Returns:
        Em quanto tempo vai acontecer, ou por que não foi confirmado.
    """
    return energia.confirmar()


def cancel_power_action() -> str:
    """Cancela o desligamento ou reinício pedido ou em contagem.

    Returns:
        Confirmação do cancelamento.
    """
    return energia.cancelar()


def lock_screen() -> str:
    """Bloqueia a tela do computador. Nada é fechado.

    Returns:
        Confirmação, ou aviso de que não funcionou.
    """
    if sys.platform != "win32":
        return "Isso só funciona no Windows."
    import ctypes

    return "Tela bloqueada." if ctypes.windll.user32.LockWorkStation() else "Não consegui bloquear a tela."


def look_at_screen() -> str:
    """Captura e descreve o que está visível na tela do computador agora.

    Returns:
        Descrição do conteúdo atual da tela em português do Brasil.
    """
    try:
        from core.vision.capture import ScreenCapture
        from core.vision.analyzer import VisionAnalyzer

        logger.info("Capturando e analisando a tela...")

        captura = ScreenCapture()
        analisador = VisionAnalyzer()

        # Capturar screenshot
        img, caminho = captura.capture()
        print(f"📸 Screenshot capturado: {caminho}")

        # Analisar com Gemini Vision
        descricao = analisador.describe_screen(img)

        logger.info(f"Descrição da tela: '{descricao[:80]}'")
        return descricao

    except Exception as e:
        logger.error(f"Erro ao analisar a tela: {e}")
        return f"Erro ao analisar a tela: {e}"


def change_expression(emotion: str) -> str:
    """Altera a expressão facial da Nina no VTube Studio.

    Args:
        emotion: Emoção válida a ser exibida (alegria, tristeza, surpresa, raiva, neutro).

    Returns:
        Mensagem confirmando a mudança ou aviso que o avatar está desabilitado.
    """
    from core.utils.config_loader import carregar_config
    config = carregar_config()
    
    if not config.get("avatar", {}).get("enabled", False):
        return "Avatar desabilitado no config.yaml"

    try:
        from core.avatar.vtube import get_global_vtube
        vtube = get_global_vtube()
        if vtube and vtube.connected:
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(vtube.trigger_expression(emotion))
            except RuntimeError:
                asyncio.run(vtube.trigger_expression(emotion))
                
            return f"Expressão '{emotion}' ativada com sucesso no VTube Studio."
        
        return "VTube Studio não conectado, mas emoção anotada."
    except ImportError:
        return "Falha ao carregar componente do VTube Studio."


