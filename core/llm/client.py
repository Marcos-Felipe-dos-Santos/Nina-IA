"""
core.llm.client
===============
Cliente LLM para comunicação com a API do Google Gemini.
Suporta streaming, histórico de conversa, retry automático e function calling.
"""

import asyncio
import contextlib
import json
import logging
import os
from datetime import datetime
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from core.utils.config_loader import obter_secao

logger = logging.getLogger(__name__)

# Limite de idas e voltas com ferramentas em uma mesma resposta
_MAX_RODADAS_DE_FERRAMENTAS = 5


def _agora() -> str:
    """Data e hora por extenso, sem depender do idioma do sistema."""
    dias = ("segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo")
    agora = datetime.now()
    return f"{dias[agora.weekday()]}, {agora:%d/%m/%Y, %H:%M}"


def _partes(chunk: Any) -> List[Any]:
    """Retorna as partes de conteúdo de um trecho do Gemini."""
    candidato = chunk.candidates[0] if chunk.candidates else None
    conteudo = candidato.content if candidato else None
    return list(conteudo.parts or []) if conteudo else []


class NinaLLM:
    """Cliente LLM da Nina usando Google Gemini.

    Gerencia a comunicação com a API Gemini, incluindo:
    - Streaming de tokens em tempo real
    - Histórico de conversa com limite configurável
    - System prompt com personalidade da Nina
    - Retry automático em caso de falhas
    - Function calling nativo (tool use)

    Attributes:
        model: Nome do modelo Gemini.
        temperature: Temperatura de geração (criatividade).
        max_tokens: Limite máximo de tokens na resposta.
        max_history: Número máximo de mensagens no histórico.
        max_retries: Número de tentativas em caso de erro.
        streaming: Se deve usar streaming de resposta.
        system_prompt: Instrução de sistema com a personalidade da Nina.
    """

    def __init__(self) -> None:
        """Inicializa o cliente LLM com parâmetros do config.yaml."""
        config_llm = obter_secao("llm")

        self.provider: str = os.environ.get("LLM_PROVIDER", config_llm.get("provider", "gemini")).lower()
        self.gemini_model: str = config_llm.get("gemini_model", "gemini-3.5-flash-lite")
        self.gemini_fallback_model: Optional[str] = config_llm.get("gemini_fallback_model")
        self.timeout_seconds: float = config_llm.get("timeout_seconds", 15)
        self.hedge_seconds: float = config_llm.get("hedge_seconds", 0.9)
        self.ollama_model: str = config_llm.get("ollama_model", "llama3")
        self.ollama_url: str = config_llm.get("ollama_url", "http://localhost:11434")

        self.model = self.gemini_model if self.provider == "gemini" else self.ollama_model

        self.temperature: float = config_llm.get("temperature", 0.7)
        self.max_tokens: int = config_llm.get("max_tokens", 1024)
        self.thinking_level: Optional[str] = config_llm.get("thinking_level")
        self.max_history: int = config_llm.get("max_history", 20)
        self.max_retries: int = config_llm.get("max_retries", 3)
        self.streaming: bool = config_llm.get("streaming", True)
        self.system_prompt: str = config_llm.get("system_prompt", "").strip()

        # API key: prioridade para variável de ambiente
        self._api_key: str = (
            os.environ.get("GEMINI_API_KEY", "")
            or config_llm.get("api_key", "")
        )

        # Personalidade e fatos do usuário, relidos a cada pedido
        self.contexto_extra: Optional[Callable[[], str]] = None

        # Histórico de conversa: lista de dicts {"role": ..., "content": ...}
        self._historico: List[Dict[str, str]] = []

        # Tools para function calling (lista de funções Python)
        self._tools: Optional[List[Callable]] = None

        # Cliente Gemini será inicializado sob demanda
        self._client = None
        
        if self.provider == "ollama":
            self._verificar_ollama()

        logger.info(
            f"NinaLLM configurado: provider={self.provider}, model={self.model}, "
            f"temperature={self.temperature}, max_history={self.max_history}, "
            f"streaming={self.streaming}"
        )

    def _verificar_ollama(self) -> None:
        """Verifica se o servidor Ollama está rodando. Faz fallback para Gemini se falhar."""
        import urllib.request
        try:
            logger.info(f"Verificando servidor Ollama em {self.ollama_url}...")
            urllib.request.urlopen(f"{self.ollama_url}/api/tags", timeout=2)
            logger.info("Servidor Ollama detectado com sucesso.")
        except Exception as e:
            logger.warning(
                f"⚠️ Servidor Ollama inativo no endpoint {self.ollama_url} ({e}). "
                "Fazendo fallback automático para o Gemini."
            )
            self.provider = "gemini"
            self.model = self.gemini_model

    def configurar_tools(self, tools: List[Callable]) -> None:
        """Configura as ferramentas disponíveis para function calling.

        Args:
            tools: Lista de funções Python com docstrings e type hints.
                   O Gemini SDK gera o schema automaticamente.
        """
        self._tools = tools
        nomes = [f.__name__ for f in tools]
        logger.info(f"Tools configuradas para function calling: {nomes}")

    def _inicializar_client(self) -> Any:
        """Retorna o cliente Google GenAI compartilhado (singleton).

        Returns:
            Cliente genai inicializado.

        Raises:
            ValueError: Se a API key não estiver configurada.
        """
        if self._client is None:
            from core.utils.genai_client import get_genai_client
            self._client = get_genai_client()
            logger.info("NinaLLM usando cliente GenAI compartilhado.")

        return self._client

    def _construir_contents(self, prompt: str) -> List[Dict[str, Any]]:
        """Constrói a lista de conteúdos para enviar à API.

        Combina o histórico de conversa com a nova mensagem.

        Args:
            prompt: Nova mensagem do usuário.

        Returns:
            Lista de dicts no formato esperado pela API Gemini.
        """
        contents = []

        # Adicionar histórico
        for msg in self._historico:
            contents.append({
                "role": msg["role"],
                "parts": [{"text": msg["content"]}],
            })

        # Adicionar nova mensagem do usuário
        contents.append({
            "role": "user",
            "parts": [{"text": prompt}],
        })

        return contents

    def _gerenciar_historico(self, prompt: str, resposta: str) -> None:
        """Adiciona a troca ao histórico e aplica o limite.

        Args:
            prompt: Mensagem do usuário.
            resposta: Resposta do modelo.
        """
        self._historico.append({"role": "user", "content": prompt})
        self._historico.append({"role": "model", "content": resposta})

        # Aplicar limite de histórico (mantém últimas N mensagens)
        if len(self._historico) > self.max_history:
            excesso = len(self._historico) - self.max_history
            self._historico = self._historico[excesso:]
            logger.debug(
                f"Histórico truncado: removidas {excesso} mensagens antigas."
            )

    def _instrucao(self) -> str:
        """Junta o system prompt com a personalidade."""
        extra = self.contexto_extra() if self.contexto_extra else ""
        return f"{self.system_prompt}\n\n{extra}".strip()

    async def extrair_json(self, pedido: str, esquema: Dict[str, Any]) -> Dict[str, Any]:
        """Faz um pedido fora da conversa e devolve a resposta em JSON.

        Raises:
            Exception: Se nenhum modelo responder com um JSON válido.
        """
        if self.provider == "ollama":
            import ollama

            resposta = await ollama.AsyncClient(host=self.ollama_url).chat(
                model=self.model,
                messages=[{"role": "user", "content": pedido}],
                format=esquema,
                options={"temperature": 0},
            )
            return json.loads(resposta["message"]["content"])

        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_json_schema=esquema,
            http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
        )
        cliente = self._inicializar_client()
        modelos = [m for m in (self.gemini_fallback_model, self.model) if m]
        for restantes, modelo in enumerate(modelos, 1 - len(modelos)):
            try:
                resposta = await cliente.aio.models.generate_content(
                    model=modelo, contents=pedido, config=config
                )
                return json.loads(resposta.text)
            except Exception as erro:
                if restantes == 0:
                    raise
                logger.info("Extração com %s falhou: %r", modelo, erro)
        raise RuntimeError("nenhum modelo configurado")

    def _construir_config(self) -> Any:
        """Constrói a configuração de geração incluindo tools se disponíveis.

        Returns:
            GenerateContentConfig com system prompt, temperatura e tools.
        """
        from google.genai import types

        config_params = {
            # Com a hora aqui, perguntas simples dispensam uma ferramenta.
            "system_instruction": f"{self._instrucao()}\nAgora: {_agora()}. Responda data e hora direto, sem ferramenta.".strip(),
            "temperature": self.temperature,
            "max_output_tokens": self.max_tokens,
            "http_options": types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
        }

        # O raciocínio do modelo também consome max_output_tokens.
        if self.thinking_level:
            config_params["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level
            )

        # Adicionar tools se configuradas
        if self._tools:
            config_params["tools"] = self._tools
            # As ferramentas rodam em _conversar_gemini: com pedidos em disputa,
            # a execução automática poderia repetir a mesma ação.
            config_params["automatic_function_calling"] = (
                types.AutomaticFunctionCallingConfig(disable=True)
            )

        return types.GenerateContentConfig(**config_params)

    async def ask(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Envia uma mensagem e retorna a resposta completa.

        Args:
            prompt: Mensagem do usuário.
            history: Histórico externo opcional (sobrescreve o interno
                     apenas para esta chamada).

        Returns:
            Texto completo da resposta do modelo.

        Raises:
            RuntimeError: Se todas as tentativas falharem.
        """
        historico_anterior = self._historico
        if history is not None:
            self._historico = history.copy()
        try:
            return "".join([trecho async for trecho in self.conversar(prompt)]).strip()
        finally:
            if history is not None:
                self._historico = historico_anterior

    async def conversar(self, prompt: str) -> AsyncIterator[str]:
        """Envia uma mensagem e entrega a resposta em trechos, conforme chegam.

        Executa as ferramentas pedidas pelo modelo antes de continuar.

        Args:
            prompt: Mensagem do usuário.

        Yields:
            Trechos do texto da resposta.

        Raises:
            RuntimeError: Se todas as tentativas falharem.
        """
        if self.provider == "ollama":
            resposta = await self._ask_ollama(prompt)
            yield resposta
        else:
            resposta = ""
            async for trecho in self._conversar_gemini(prompt):
                resposta += trecho
                yield trecho

        self._gerenciar_historico(prompt, resposta.strip())

    def registrar_interrupcao(self, prompt: str, dito: str) -> None:
        """Guarda no histórico uma resposta cortada pelo usuário."""
        self._gerenciar_historico(prompt, f"{dito}…")

    async def aquecer(self) -> None:
        """Abre a conexão com o Gemini antes da primeira conversa."""
        if self.provider != "gemini":
            return
        try:
            await self._inicializar_client().aio.models.get(model=self.model)
        except Exception as e:
            logger.debug(f"Não foi possível aquecer a conexão: {e!r}")

    async def _conversar_gemini(self, prompt: str) -> AsyncIterator[str]:
        """Conversa com o Gemini, com as ferramentas executadas localmente."""
        from google.genai import types

        contents = self._construir_contents(prompt)
        config = self._construir_config()
        ferramentas = {f.__name__: f for f in self._tools or []}

        for _ in range(_MAX_RODADAS_DE_FERRAMENTAS):
            partes = []
            async with contextlib.aclosing(self._disputar(contents, config)) as fluxo:
                async for chunk in fluxo:
                    novas = _partes(chunk)
                    partes.extend(novas)
                    for parte in novas:
                        if parte.text and not parte.thought:
                            yield parte.text

            chamadas = [p.function_call for p in partes if p.function_call]
            if not chamadas:
                return

            respostas = []
            for chamada in chamadas:
                resultado = await self._executar_ferramenta(ferramentas, chamada)
                resposta = types.Part.from_function_response(
                    name=chamada.name, response={"result": resultado}
                )
                resposta.function_response.id = chamada.id
                respostas.append(resposta)
            contents.append(types.Content(role="model", parts=partes))
            contents.append(types.Content(role="user", parts=respostas))

        logger.warning("Limite de rodadas de ferramentas atingido.")

    @staticmethod
    async def _executar_ferramenta(ferramentas: Dict[str, Callable], chamada: Any) -> str:
        """Executa uma ferramenta pedida pelo modelo, sem bloquear a conversa."""
        argumentos = dict(chamada.args or {})
        print(f"🔧 Executando: {chamada.name}({argumentos})")
        funcao = ferramentas.get(chamada.name)
        if funcao is None:
            return f"Ferramenta '{chamada.name}' não existe."
        try:
            return str(await asyncio.to_thread(funcao, **argumentos))
        except Exception as e:
            logger.warning(f"Ferramenta '{chamada.name}' falhou: {e!r}")
            return f"Erro ao executar a ferramenta: {e}"

    async def _disputar(self, contents: Any, config: Any) -> AsyncIterator[Any]:
        """Entrega a resposta do pedido que começar a responder primeiro.

        O tempo do Gemini varia de meio segundo a vários segundos para o mesmo
        pedido. Se o primeiro demorar, outro é enviado e o mais rápido vence;
        os demais são cancelados.
        """
        modelos = [
            self.gemini_fallback_model if n % 2 and self.gemini_fallback_model else self.model
            for n in range(self.max_retries)
        ]
        ultimo_erro: Optional[BaseException] = None
        pendentes: Dict[asyncio.Task, str] = {}
        fluxo = None

        try:
            while fluxo is None and (modelos or pendentes):
                if modelos:
                    modelo = modelos.pop(0)
                    tarefa = asyncio.create_task(self._abrir_fluxo(modelo, contents, config))
                    pendentes[tarefa] = modelo

                prontos, _ = await asyncio.wait(
                    pendentes,
                    timeout=self.hedge_seconds if modelos else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for tarefa in prontos:
                    modelo = pendentes.pop(tarefa)
                    if tarefa.exception() is not None:
                        ultimo_erro = tarefa.exception()
                        logger.warning(f"Gemini ({modelo}) falhou: {ultimo_erro!r}")
                    elif fluxo is None:
                        fluxo = tarefa.result()
                        logger.info(f"Gemini: {modelo} respondeu primeiro.")
        finally:
            for tarefa in pendentes:
                tarefa.cancel()

        if fluxo is None:
            raise RuntimeError(
                f"Todas as {self.max_retries} tentativas falharam. "
                f"Último erro: {ultimo_erro}"
            )

        primeiro, restante = fluxo
        yield primeiro
        async for chunk in restante:
            yield chunk

    async def _abrir_fluxo(
        self, modelo: str, contents: Any, config: Any
    ) -> Tuple[Any, AsyncIterator[Any]]:
        """Envia o pedido e espera o primeiro trecho com conteúdo."""
        client = self._inicializar_client()

        async def abrir() -> Tuple[Any, AsyncIterator[Any]]:
            fluxo = await client.aio.models.generate_content_stream(
                model=modelo, contents=contents, config=config
            )
            async for chunk in fluxo:
                if any(p.text or p.function_call for p in _partes(chunk)):
                    return chunk, fluxo
            raise RuntimeError("resposta vazia")

        return await asyncio.wait_for(abrir(), self.timeout_seconds)

    async def _ask_ollama(self, prompt: str) -> str:
        """Envia requisição usando o provedor Ollama local.
        
        Args:
            prompt: Mensagem do usuário.
            
        Returns:
            Texto completo da resposta final.
        """
        import ollama
        logger.info(f"Enviando ao Ollama ({self.model})...")
        
        messages = []
        if instrucao := self._instrucao():
            messages.append({"role": "system", "content": f"{instrucao}\nAgora: {_agora()}."})
            
        for msg in self._historico:
            # model is 'assistant' in ollama
            role = "assistant" if msg["role"] == "model" else msg["role"]
            messages.append({"role": role, "content": msg["content"]})
            
        messages.append({"role": "user", "content": prompt})

        client = ollama.AsyncClient(host=self.ollama_url)
        texto_completo = ""
        
        if self.streaming:
            print("🤖 Nina: ", end="", flush=True)
            async for chunk in await client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": self.temperature, "num_predict": self.max_tokens},
                stream=True,
            ):
                content = chunk.get("message", {}).get("content", "")
                if content:
                    print(content, end="", flush=True)
                    texto_completo += content
            print()
        else:
            response = await client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": self.temperature, "num_predict": self.max_tokens},
                stream=False,
            )
            texto_completo = response.get("message", {}).get("content", "").strip()
            print(f"🤖 Nina: {texto_completo}")

        return texto_completo.strip()

    def ask_sync(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Versão síncrona de `ask()` para uso fora de contextos async.

        Args:
            prompt: Mensagem do usuário.
            history: Histórico externo opcional.

        Returns:
            Texto completo da resposta do modelo.
        """
        return asyncio.run(self.ask(prompt, history))

    @property
    def historico(self) -> List[Dict[str, str]]:
        """Retorna uma cópia do histórico de conversa atual."""
        return self._historico.copy()

    @property
    def tem_tools(self) -> bool:
        """Verifica se há tools configuradas."""
        return self._tools is not None and len(self._tools) > 0

    def limpar_historico(self) -> None:
        """Limpa o histórico de conversa."""
        self._historico.clear()
        logger.info("Histórico de conversa limpo.")

    def obter_info(self) -> Dict[str, Any]:
        """Retorna informações sobre o estado atual do cliente.

        Returns:
            Dicionário com modelo, histórico e configurações.
        """
        return {
            "model": self.model,
            "provider": self.provider,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_history": self.max_history,
            "historico_atual": len(self._historico),
            "streaming": self.streaming,
            "system_prompt_ativo": bool(self.system_prompt),
            "tools_ativas": len(self._tools) if self._tools else 0,
        }
