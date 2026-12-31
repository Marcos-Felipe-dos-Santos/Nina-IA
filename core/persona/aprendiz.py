"""
core.persona.aprendiz
=====================
De tempos em tempos, separa o que vale guardar da conversa: gostos que a
Nina revelou, fatos sobre o usuário e acontecimentos.
"""

import logging
from typing import Any, Dict, List, Tuple

from core.persona.perfil import Perfil

logger = logging.getLogger(__name__)

ESQUEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "gostos_da_nina": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "assunto": {"type": "string"},
                    "escolha": {"type": "string"},
                    "pedido_do_usuario": {"type": "boolean"},
                },
                "required": ["assunto", "escolha", "pedido_do_usuario"],
            },
        },
        "fatos_do_usuario": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fato": {"type": "string"},
                    "substitui": {"type": "string"},
                },
                "required": ["fato", "substitui"],
            },
        },
        "acontecimentos": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["gostos_da_nina", "fatos_do_usuario", "acontecimentos"],
}

_INSTRUCAO = """Você organiza a memória da Nina, uma assistente com personalidade própria. Leia a conversa e devolva só o que vale guardar. Na maioria das vezes não há nada: use listas vazias.

gostos_da_nina: gosto, opinião ou traço permanente que a NINA afirmou ter e que não está na lista dela. assunto é curto e específico ("série favorita", "time", "bebida favorita"); escolha é só o nome ou a frase curta. pedido_do_usuario é true somente se o USUÁRIO mandou ela ter esse gosto ("a partir de agora você torce para..."). Emoções do momento, elogios e reações não são gostos. Pergunta do usuário não é gosto da Nina.

fatos_do_usuario: algo duradouro que o USUÁRIO contou sobre si (nome, família, trabalho, gostos, planos). Escreva em terceira pessoa, em uma frase curta, começando por "O usuário". Se muda um fato já conhecido, copie esse fato exatamente em substitui; senão deixe substitui vazio. Não repita o que já se sabe. Nunca guarde senhas, documentos ou dados de cartão.

acontecimentos: frases em terceira pessoa sobre algo que aconteceu na vida do usuário ou um assunto marcante da conversa, que faria falta em outro dia, com a data se importar. Não escreva o nome da Nina. Não contam: perguntas de hora, contas, piadas, cumprimentos, lembretes, pedidos ao computador, perguntas sobre os gostos dela e o que já entrou nas listas acima."""


def montar_pedido(perfil: Perfil, trocas: List[Tuple[str, str]], hoje: str) -> str:
    """Monta o pedido com o que já se sabe e as últimas trocas (usuário, Nina)."""

    def lista(itens: List[str]) -> str:
        return "\n".join(f"- {i}" for i in itens) or "(nada)"

    gostos = lista([f"{g['assunto']}: {g['escolha']}" for g in perfil.gostos()])
    conversa = "\n".join(f"Usuário: {u}\nNina: {n}" for u, n in trocas)
    return (
        f"{_INSTRUCAO}\n\nHoje: {hoje}\n\nGostos da Nina já guardados:\n{gostos}\n\n"
        f"Fatos já conhecidos do usuário:\n{lista(perfil.fatos())}\n\n"
        f"CONVERSA\n{conversa}"
    )


def guardar(perfil: Perfil, achados: Dict[str, Any]) -> List[str]:
    """Guarda gostos e fatos; devolve os acontecimentos."""
    for g in achados.get("gostos_da_nina") or []:
        if perfil.aprender_gosto(
            g.get("assunto", ""), g.get("escolha", ""), bool(g.get("pedido_do_usuario"))
        ):
            print(f"🧠 Gosto guardado: {g['assunto']} = {g['escolha']}")
    for f in achados.get("fatos_do_usuario") or []:
        if perfil.aprender_fato(f.get("fato", ""), f.get("substitui") or None):
            print(f"🧠 Sobre você: {f['fato']}")
    return [a.strip() for a in achados.get("acontecimentos") or [] if a.strip()]
