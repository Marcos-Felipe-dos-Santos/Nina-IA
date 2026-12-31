"""
core.persona.perfil
===================
Quem a Nina é (gostos definidos pelo dono e gostos que ela mesma escolheu)
e o que ela sabe sobre o usuário.

Os gostos definidos ficam em personalidade.yaml; o resto é aprendido nas
conversas e fica em data/perfil.json.
"""

import json
import logging
import os
import re
import threading
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARQUIVO_DO_DONO = _PROJECT_ROOT / "personalidade.yaml"
ARQUIVO_APRENDIDO = _PROJECT_ROOT / "data" / "perfil.json"

# Fatos sobre o usuário mantidos; os mais antigos saem primeiro
_MAX_FATOS = 60

_REGRAS = """Se perguntarem um gosto ou opinião sua que não está na lista, escolha na hora algo real e específico que combine com o resto da sua personalidade, e responda com convicção. Não diga que não tem gostos nem que ainda não decidiu.
Nunca contradiga a lista. Só fale dos seus gostos quando o assunto pedir.
Se perguntarem a sério se você é humana, diga que é uma IA."""


def chave(assunto: str) -> str:
    """Reduz o assunto ao essencial: 'Série favorita' e 'serie' são o mesmo."""
    sem_acento = unicodedata.normalize("NFKD", assunto.lower())
    texto = "".join(c for c in sem_acento if not unicodedata.combining(c))
    texto = re.sub(r"\b(favorit|preferid)[oa]s?\b|\b(de|do|da|que|gosta|meu|minha)\b", " ", texto)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", texto).split())


class Perfil:
    """Junta os gostos do dono com o que foi aprendido nas conversas."""

    def __init__(
        self, do_dono: Path = ARQUIVO_DO_DONO, aprendido: Path = ARQUIVO_APRENDIDO
    ) -> None:
        self._do_dono = Path(do_dono)
        self._aprendido = Path(aprendido)
        self._trava = threading.RLock()
        self._lido_em: Optional[float] = None
        self._dono: Dict[str, Any] = {"jeito": "", "gostos": {}}
        self._dados = self._ler_aprendido()

    # ── Arquivos ────────────────────────────────────────────

    def _ler_aprendido(self) -> Dict[str, Any]:
        vazio: Dict[str, Any] = {"gostos": [], "usuario": []}
        if not self._aprendido.exists():
            return vazio
        try:
            return {**vazio, **json.loads(self._aprendido.read_text(encoding="utf-8"))}
        except ValueError as erro:
            # Guarda o arquivo ruim em vez de gravar por cima dele
            copia = self._aprendido.with_suffix(".danificado.json")
            os.replace(self._aprendido, copia)
            logger.error("perfil.json estava danificado; guardado em %s (%s)", copia, erro)
            return vazio

    def _gravar(self) -> None:
        self._aprendido.parent.mkdir(parents=True, exist_ok=True)
        parcial = self._aprendido.with_suffix(".tmp")
        with open(parcial, "w", encoding="utf-8") as arquivo:
            json.dump(self._dados, arquivo, ensure_ascii=False, indent=2)
            arquivo.flush()
            os.fsync(arquivo.fileno())
        os.replace(parcial, self._aprendido)

    def _ler_do_dono(self) -> Dict[str, Any]:
        """Relê personalidade.yaml quando ele muda; um erro mantém o anterior."""
        try:
            alterado = self._do_dono.stat().st_mtime
        except OSError:
            return self._dono
        if alterado != self._lido_em:
            self._lido_em = alterado
            try:
                bruto = yaml.safe_load(self._do_dono.read_text(encoding="utf-8")) or {}
                self._dono = {
                    "jeito": str(bruto.get("jeito") or "").strip(),
                    "gostos": {
                        str(k): str(v) for k, v in (bruto.get("gostos") or {}).items() if v is not None
                    },
                }
            except (yaml.YAMLError, AttributeError) as erro:
                print("⚠️  personalidade.yaml tem um erro; usando a versão anterior.")
                logger.warning("personalidade.yaml inválido: %s", erro)
        return self._dono

    # ── Leitura ─────────────────────────────────────────────

    def gostos(self) -> List[Dict[str, str]]:
        """Todos os gostos; os do dono vêm primeiro e ganham dos demais."""
        with self._trava:
            todos = [
                {"assunto": a, "escolha": e, "origem": "dono"}
                for a, e in self._ler_do_dono()["gostos"].items()
            ]
            usados = {chave(g["assunto"]) for g in todos}
            return todos + [g for g in self._dados["gostos"] if chave(g["assunto"]) not in usados]

    def fatos(self) -> List[str]:
        """O que a Nina sabe sobre o usuário, do mais antigo ao mais novo."""
        with self._trava:
            return [f["fato"] for f in self._dados["usuario"]]

    def para_prompt(self) -> str:
        """Texto com a personalidade e os fatos, para a instrução do modelo."""
        with self._trava:
            partes = ["SUA PERSONALIDADE"]
            if jeito := self._ler_do_dono()["jeito"]:
                partes.append(jeito)
            partes += [f"- {g['assunto']}: {g['escolha']}" for g in self.gostos()]
            partes.append(_REGRAS)
            if fatos := self.fatos():
                partes.append("O QUE VOCÊ SABE SOBRE O USUÁRIO (use só quando ajudar)")
                partes += [f"- {f}" for f in fatos]
            return "\n".join(partes)

    # ── Aprendizado ─────────────────────────────────────────

    def aprender_gosto(self, assunto: str, escolha: str, pedido_do_usuario: bool = False) -> bool:
        """Guarda um gosto da Nina.

        O que já foi decidido só muda se o usuário pedir, e o que está em
        personalidade.yaml nunca muda por aqui.
        """
        assunto, escolha = assunto.strip(), escolha.strip()
        if not chave(assunto) or not escolha:
            return False
        with self._trava:
            atual = next((g for g in self.gostos() if chave(g["assunto"]) == chave(assunto)), None)
            if atual and (atual["origem"] == "dono" or not pedido_do_usuario):
                return False
            novo = {
                "assunto": assunto,
                "escolha": escolha,
                "origem": "conversa" if pedido_do_usuario else "nina",
                "data": datetime.now().isoformat(timespec="seconds"),
            }
            self._dados["gostos"] = [
                g for g in self._dados["gostos"] if chave(g["assunto"]) != chave(assunto)
            ] + [novo]
            self._gravar()
            return True

    def aprender_fato(self, fato: str, substitui: Optional[str] = None) -> bool:
        """Guarda um fato sobre o usuário, no lugar de outro se ele mudou."""
        fato = fato.strip()
        with self._trava:
            restantes = [f for f in self._dados["usuario"] if f["fato"] != substitui]
            if not fato or any(chave(f["fato"]) == chave(fato) for f in restantes):
                return False
            restantes.append({"fato": fato, "data": datetime.now().isoformat(timespec="seconds")})
            self._dados["usuario"] = restantes[-_MAX_FATOS:]
            self._gravar()
            return True

    def esquecer(self, tipo: str, texto: str) -> bool:
        """Apaga um gosto (pelo assunto) ou um fato (pelo texto) aprendido."""
        lista, campo = ("gostos", "assunto") if tipo == "gosto" else ("usuario", "fato")
        with self._trava:
            restantes = [i for i in self._dados[lista] if i[campo] != texto]
            if len(restantes) == len(self._dados[lista]):
                return False
            self._dados[lista] = restantes
            self._gravar()
            return True


_perfil: Optional[Perfil] = None


def get_perfil() -> Perfil:
    """Retorna o perfil compartilhado."""
    global _perfil
    if _perfil is None:
        _perfil = Perfil()
    return _perfil
