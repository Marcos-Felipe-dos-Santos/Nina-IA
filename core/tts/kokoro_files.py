"""
core.tts.kokoro_files
=====================
Baixa e confere os arquivos do modelo Kokoro em formato ONNX.
"""

import hashlib
import logging
import urllib.request
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)

_MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"
_BASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"
)
_ARQUIVOS = {
    "kokoro-v1.0.onnx": "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


def _baixar(nome: str, sha256: str) -> Path:
    """Baixa um arquivo, se ainda não existir, e confere o hash publicado."""
    destino = _MODELS_DIR / nome
    if destino.exists():
        return destino

    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(nome + ".part")
    logger.info("Baixando %s (apenas na primeira vez)...", nome)

    digest = hashlib.sha256()
    with urllib.request.urlopen(_BASE_URL + nome, timeout=30) as resposta:
        with open(parcial, "wb") as arquivo:
            while bloco := resposta.read(1 << 20):
                arquivo.write(bloco)
                digest.update(bloco)

    if digest.hexdigest() != sha256:
        parcial.unlink(missing_ok=True)
        raise RuntimeError(f"O arquivo {nome} foi baixado com erro. Tente novamente.")

    parcial.replace(destino)
    return destino


def obter_arquivos_kokoro() -> Tuple[Path, Path]:
    """Retorna os caminhos do modelo e das vozes, baixando-os se necessário."""
    modelo, vozes = (_baixar(nome, sha) for nome, sha in _ARQUIVOS.items())
    return modelo, vozes
