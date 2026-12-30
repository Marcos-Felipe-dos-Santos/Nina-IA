"""
core.avatar.face
================
Calcula o rosto do avatar a cada quadro: boca, piscadas, humor e movimento.
Não conhece o VTube Studio; apenas devolve os valores dos parâmetros.
"""

import math
import random
from typing import Dict, Optional, Tuple

import numpy as np

QUADROS_POR_SEGUNDO = 30

# Humor de cada emoção: (sorriso, sobrancelhas, abertura dos olhos), de 0 a 1.
_HUMORES: Dict[str, Tuple[float, float, float]] = {
    "neutro": (0.5, 0.5, 0.65),
    "alegria": (0.85, 0.75, 0.7),
    "tristeza": (0.05, 0.15, 0.5),
    "surpresa": (0.45, 1.0, 1.0),
    "raiva": (0.1, 0.0, 0.6),
}
_DURACAO_PISCADA = 0.16


def calcular_niveis(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Converte a fala na abertura da boca (0 a 1) de cada quadro."""
    tamanho = max(1, sample_rate // QUADROS_POR_SEGUNDO)
    total = len(audio) // tamanho
    if total == 0:
        return np.zeros(0, dtype=np.float32)

    blocos = np.asarray(audio[: total * tamanho], dtype=np.float32).reshape(total, -1)
    volume = np.sqrt((blocos**2).mean(axis=1))
    referencia = float(np.percentile(volume, 90))
    if referencia < 1e-4:
        return np.zeros(total, dtype=np.float32)
    # Ruído baixo vira boca fechada; a raiz destaca as sílabas mais fracas.
    return np.sqrt(np.clip(volume / referencia - 0.08, 0.0, 1.0))


class Rosto:
    """Estado do rosto, atualizado a cada quadro."""

    def __init__(self) -> None:
        self.emocao = "neutro"
        self._fala: Optional[Tuple[np.ndarray, float]] = None
        self._humor = _HUMORES["neutro"]
        self._boca = 0.0
        self._proxima_piscada = 0.0

    def iniciar_fala(self, niveis: np.ndarray, inicio: float) -> None:
        """Registra a fala que começa a soar no instante `inicio`."""
        self._fala = (niveis, inicio)

    def parar_fala(self) -> None:
        """Fecha a boca."""
        self._fala = None

    def fim_da_fala(self) -> Optional[float]:
        """Instante em que a última fala termina, se houver."""
        if self._fala is None:
            return None
        niveis, inicio = self._fala
        return inicio + len(niveis) / QUADROS_POR_SEGUNDO

    def _nivel_da_boca(self, agora: float) -> float:
        if self._fala is None:
            return 0.0
        niveis, inicio = self._fala
        indice = math.floor((agora - inicio) * QUADROS_POR_SEGUNDO)
        return float(niveis[indice]) if 0 <= indice < len(niveis) else 0.0

    def _abertura_da_piscada(self, agora: float) -> float:
        if agora > self._proxima_piscada + _DURACAO_PISCADA:
            self._proxima_piscada = agora + random.uniform(2.0, 5.5)
        progresso = (agora - self._proxima_piscada) / _DURACAO_PISCADA
        return abs(2 * progresso - 1) if 0 <= progresso <= 1 else 1.0

    def quadro(self, agora: float) -> Dict[str, float]:
        """Retorna os parâmetros de rastreamento do VTube Studio."""
        alvo = _HUMORES.get(self.emocao, _HUMORES["neutro"])
        self._humor = tuple(a + (b - a) * 0.15 for a, b in zip(self._humor, alvo))
        sorriso, sobrancelhas, olhos = self._humor

        self._boca += (self._nivel_da_boca(agora) - self._boca) * 0.65
        olhos *= self._abertura_da_piscada(agora)

        # Balanço suave, um pouco maior enquanto fala.
        energia = 1.0 + self._boca
        return {
            "MouthOpen": min(1.0, self._boca * 0.8),
            "MouthSmile": sorriso,
            "Brows": sobrancelhas,
            "EyeOpenLeft": olhos,
            "EyeOpenRight": olhos,
            "FaceAngleX": 5.0 * math.sin(agora * 0.6),
            "FaceAngleY": 2.5 * math.sin(agora * 0.9) + 3.0 * self._boca,
            "FaceAngleZ": 4.0 * energia * math.sin(agora * 0.75 + 1.0),
        }
