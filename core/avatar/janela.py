"""
core.avatar.janela
==================
Janela flutuante com o avatar sem fundo, por cima das outras janelas.
Recebe a imagem do VTube Studio pelo Spout2. Uso: python -m core.avatar.janela
"""

import ctypes
import json
import logging
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PySide6.QtCore import QAbstractNativeEventFilter, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QGuiApplication, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from core.utils.config_loader import obter_secao

logger = logging.getLogger(__name__)

_ARQUIVO_POSICAO = Path(__file__).resolve().parents[2] / "data" / "janela.json"
_REMETENTE = "VTubeStudioSpout"
_QUADROS_POR_SEGUNDO = 30
_ALTURA_MINIMA, _ALTURA_MAXIMA = 120, 1400
_MARGEM = 24
_GL_BGRA = 0x80E1

_WM_HOTKEY = 0x0312
_MODIFICADORES = {"alt": 1, "ctrl": 2, "shift": 4, "win": 8}


def caixa_do_avatar(alfa: np.ndarray) -> Optional[QRect]:
    """Retorna o retângulo com pixels visíveis, ou None se tudo for transparente."""
    visivel = alfa > 8
    colunas = np.flatnonzero(visivel.any(axis=0))
    linhas = np.flatnonzero(visivel.any(axis=1))
    if len(colunas) == 0:
        return None
    return QRect(QPoint(int(colunas[0]), int(linhas[0])), QPoint(int(colunas[-1]), int(linhas[-1])))


def interpretar_atalho(texto: str) -> Tuple[int, int]:
    """Converte "Ctrl+Alt+N" nos códigos usados pelo Windows."""
    *modificadores, tecla = [parte.strip().lower() for parte in texto.split("+")]
    if len(tecla) != 1 or not tecla.isalnum():
        raise ValueError(f"Atalho inválido: {texto}")
    return sum(_MODIFICADORES[m] for m in modificadores), ord(tecla.upper())


class _FiltroDeAtalho(QAbstractNativeEventFilter):
    """Avisa quando o atalho global é pressionado."""

    def __init__(self, ao_pressionar) -> None:
        super().__init__()
        self._ao_pressionar = ao_pressionar

    def nativeEventFilter(self, tipo, mensagem):
        if wintypes.MSG.from_address(int(mensagem)).message == _WM_HOTKEY:
            self._ao_pressionar()
        return False, 0


class JanelaAvatar(QWidget):
    """Janela sem borda e sem fundo, que deixa os cliques passarem."""

    def __init__(self, receptor=None) -> None:
        super().__init__(None)
        self.setWindowTitle("Nina")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        self._receptor = receptor
        self._quadro: Optional[np.ndarray] = None
        self._recorte: Optional[QRect] = None
        self._imagem: Optional[QImage] = None
        self._arrasto: Optional[QPoint] = None
        self.movendo = False

        self._altura = int(obter_secao("overlay").get("height", 420))
        self._base: Optional[QPoint] = None  # meio da borda inferior
        self._ler_posicao()
        self._aplicar_modo()

    # ── Posição ───────────────────────────────────────────────

    def _ler_posicao(self) -> None:
        try:
            dados = json.loads(_ARQUIVO_POSICAO.read_text(encoding="utf-8"))
            base = QPoint(dados["x"], dados["y"])
            # Ignora a posição salva em um monitor que não está mais ligado.
            if QGuiApplication.screenAt(base - QPoint(0, 10)) is not None:
                self._base, self._altura = base, dados["altura"]
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def salvar_posicao(self) -> None:
        """Guarda a posição e o tamanho para a próxima vez."""
        if self._base is None:
            return
        dados = {"x": self._base.x(), "y": self._base.y(), "altura": self._altura}
        _ARQUIVO_POSICAO.parent.mkdir(parents=True, exist_ok=True)
        _ARQUIVO_POSICAO.write_text(json.dumps(dados), encoding="utf-8")

    def _ajustar_janela(self) -> None:
        """Redimensiona a janela, mantendo fixo o meio da borda inferior."""
        if self._recorte is None:
            return
        largura = round(self._altura * self._recorte.width() / self._recorte.height())
        if self._base is None:
            area = QGuiApplication.primaryScreen().availableGeometry()
            self._base = QPoint(area.right() - largura // 2 - 20, area.bottom() + 1)
        self.setGeometry(
            self._base.x() - largura // 2, self._base.y() - self._altura, largura, self._altura
        )

    # ── Modo de mover ─────────────────────────────────────────

    def alternar_modo(self) -> None:
        """Liga ou desliga o modo de mover e redimensionar."""
        self.movendo = not self.movendo
        if not self.movendo:
            self.salvar_posicao()
        self._aplicar_modo()

    def _aplicar_modo(self) -> None:
        visivel = self.isVisible()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        # Fora do modo de mover, os cliques passam para a janela de trás.
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, not self.movendo)
        self.setCursor(
            Qt.CursorShape.SizeAllCursor if self.movendo else Qt.CursorShape.ArrowCursor
        )
        if visivel:
            self.show()

    def mousePressEvent(self, evento) -> None:
        if evento.button() == Qt.MouseButton.LeftButton and self._base is not None:
            self._arrasto = evento.globalPosition().toPoint() - self._base

    def mouseMoveEvent(self, evento) -> None:
        if self._arrasto is not None:
            self._base = evento.globalPosition().toPoint() - self._arrasto
            self._ajustar_janela()

    def mouseReleaseEvent(self, evento) -> None:
        self._arrasto = None
        self.salvar_posicao()

    def wheelEvent(self, evento) -> None:
        fator = 1.08 if evento.angleDelta().y() > 0 else 1 / 1.08
        self._altura = round(min(_ALTURA_MAXIMA, max(_ALTURA_MINIMA, self._altura * fator)))
        self._ajustar_janela()
        self.salvar_posicao()

    # ── Imagem ────────────────────────────────────────────────

    def reenquadrar(self) -> None:
        """Recalcula o recorte, por exemplo depois de mudar o zoom do modelo."""
        self._recorte = None

    def atualizar(self) -> None:
        """Busca um quadro novo no VTube Studio."""
        recebeu = self._receptor.receiveImage(self._quadro, _GL_BGRA, False, 0)
        if self._receptor.isUpdated():
            forma = (self._receptor.getSenderHeight(), self._receptor.getSenderWidth(), 4)
            self._quadro = np.zeros(forma, np.uint8)
            self._recorte = None
            return
        if recebeu and self._quadro is not None:
            self.mostrar_quadro(self._quadro)
        elif self._imagem is not None:
            self._imagem = None
            self.update()

    def mostrar_quadro(self, quadro: np.ndarray) -> None:
        """Recorta, reduz e desenha um quadro BGRA."""
        altura, largura = quadro.shape[:2]
        # Um pixel a cada quatro basta para achar o avatar.
        caixa = caixa_do_avatar(quadro[::4, ::4, 3])
        if caixa is None:
            self._imagem = None
            self.update()
            return

        caixa = QRect(caixa.x() * 4, caixa.y() * 4, caixa.width() * 4, caixa.height() * 4)
        limites = QRect(0, 0, largura, altura)
        if self._recorte is None or not self._recorte.contains(caixa & limites):
            # Só cresce, para a janela não tremer com o movimento do avatar.
            novo = caixa.adjusted(-_MARGEM, -_MARGEM, _MARGEM, _MARGEM) & limites
            self._recorte = novo if self._recorte is None else self._recorte.united(novo)
            self._ajustar_janela()

        r = self._recorte
        parte = np.ascontiguousarray(quadro[r.top() : r.bottom() + 1, r.left() : r.right() + 1])
        # O Qt exige que a cor nunca passe da transparência.
        np.minimum(parte[..., :3], parte[..., 3:], out=parte[..., :3])
        imagem = QImage(
            parte.data, r.width(), r.height(), r.width() * 4,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        escala = self.devicePixelRatioF()
        self._imagem = imagem.scaled(
            self.size() * escala,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._imagem.setDevicePixelRatio(escala)
        self.update()

    def paintEvent(self, evento) -> None:
        pintor = QPainter(self)
        if self.movendo:
            # Fundo quase invisível: sem ele, só o avatar receberia o mouse.
            pintor.fillRect(self.rect(), QColor(80, 160, 255, 40))
            pintor.setPen(QPen(QColor(80, 160, 255), 2, Qt.PenStyle.DashLine))
            pintor.drawRect(self.rect().adjusted(1, 1, -2, -2))
        if self._imagem is not None:
            pintor.drawImage(0, 0, self._imagem)


def _criar_icone() -> QIcon:
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    pintor = QPainter(pixmap)
    pintor.setRenderHint(QPainter.RenderHint.Antialiasing)
    pintor.setBrush(QColor("#b06fd0"))
    pintor.setPen(Qt.PenStyle.NoPen)
    pintor.drawEllipse(1, 1, 30, 30)
    pintor.setPen(Qt.GlobalColor.white)
    fonte = pintor.font()
    fonte.setPixelSize(20)
    fonte.setBold(True)
    pintor.setFont(fonte)
    pintor.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "N")
    pintor.end()
    return QIcon(pixmap)


def main() -> int:
    """Abre a janela flutuante e o ícone perto do relógio."""
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    if sys.platform != "win32":
        logger.error("A janela flutuante funciona apenas no Windows.")
        return 1

    import SpoutGL

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    receptor = SpoutGL.SpoutReceiver()
    if not receptor.createOpenGL():
        logger.error("Não foi possível iniciar o Spout2.")
        return 1
    receptor.setReceiverName(_REMETENTE)

    janela = JanelaAvatar(receptor)
    janela.show()

    atalho = obter_secao("overlay").get("hotkey", "Ctrl+Alt+N")
    menu = QMenu()
    mover = QAction(f"Mover e redimensionar ({atalho})", menu, checkable=True)

    def alternar() -> None:
        janela.alternar_modo()
        mover.setChecked(janela.movendo)

    mover.triggered.connect(alternar)
    menu.addAction(mover)
    mostrar = menu.addAction("Mostrar")
    mostrar.setCheckable(True)
    mostrar.setChecked(True)
    mostrar.toggled.connect(janela.setVisible)
    menu.addAction("Reenquadrar", janela.reenquadrar)
    menu.addSeparator()
    menu.addAction("Fechar janela", app.quit)

    bandeja = QSystemTrayIcon(_criar_icone(), app)
    bandeja.setToolTip("Nina")
    bandeja.setContextMenu(menu)
    bandeja.show()

    filtro = _FiltroDeAtalho(alternar)
    app.installNativeEventFilter(filtro)
    try:
        registrado = ctypes.windll.user32.RegisterHotKey(None, 1, *interpretar_atalho(atalho))
    except (ValueError, KeyError):
        registrado = False
    if not registrado:
        logger.warning("Atalho %s indisponível; use o ícone perto do relógio.", atalho)

    relogio = QTimer()
    relogio.setTimerType(Qt.TimerType.PreciseTimer)
    relogio.timeout.connect(janela.atualizar)
    relogio.start(1000 // _QUADROS_POR_SEGUNDO)

    try:
        return app.exec()
    finally:
        relogio.stop()
        receptor.releaseReceiver()


if __name__ == "__main__":
    sys.exit(main())
