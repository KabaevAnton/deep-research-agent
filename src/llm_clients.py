import json
import aiohttp
import asyncio
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum
from contextlib import asynccontextmanager


class ModelProvider(Enum):
    GIGACHAT = "gigachat"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    YANDEX = "yandex"
    GROQ = "groq"
    COHERE = "cohere"
    LOCAL = "local"


@dataclass
class LLMConfig:
    """Конфигурация для LLM"""
    provider: ModelProvider
    api_key: str
    base_url: Optional[str] = None
    model: str = field(default_factory=str)
    temperature: float = 0.7
    max_tokens: int = 2000
    stream: bool = False
    timeout: int = 30
    system_prompt: Optional[str] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    

@dataclass
class Message:
    """Сообщение в диалоге"""
    role: str  # system, user, assistant
    content: str
    name: Optional[str] = None
    
    
@dataclass
class ChatCompletion:
    """Результат завершения чата"""
    content: str
    model: str
    usage: Dict[str, int]
    finish_reason: str


class BaseAsyncLLMClient(ABC):
    """Базовый асинхронный класс для клиентов LLM"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.session: Optional[aiohttp.ClientSession] = None
        
    async def __aenter__(self):
        await self.setup_session()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close_session()
        
    async def setup_session(self):
        """Создание сессии"""
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout)
            self.session = aiohttp.ClientSession(timeout=timeout)
            
    async def close_session(self):
        """Закрытие сессии"""
        if self.session and not self.session.closed:
            await self.session.close()
            
    @abstractmethod
    async def generate(
        self, 
        prompt: str, 
        **kwargs
    ) -> ChatCompletion:
        """Асинхронная генерация ответа на промпт"""
        pass
    
    @abstractmethod
    async def generate_stream(
        self, 
        prompt: str, 
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Асинхронная потоковая генерация"""
        pass
    
    async def chat(
        self,
        messages: List[Message],
        **kwargs
    ) -> ChatCompletion:
        """Чат с историей сообщений"""
        # По умолчанию объединяем все сообщения в один промпт
        # Можно переопределить в дочерних классах
        last_user_message = next(
            (m.content for m in reversed(messages) if m.role == "user"), 
            ""
        )
        return await self.generate(last_user_message, **kwargs)
    
    def _prepare_messages(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """Подготовка сообщений в стандартном формате"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages


class AsyncGigaChatClient(BaseAsyncLLMClient):
    """Асинхронный клиент для GigaChat API"""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self.base_url = config.base_url or "https://gigachat.devices.sberbank.ru/api/v1"
        self._auth_token: Optional[str] = None
        
    async def _authenticate(self):
        """Асинхронная аутентификация в GigaChat"""
        auth_url = f"{self.base_url}/oauth"
        auth_data = {
            "scope": "GIGACHAT_API_PERS"
        }
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/x-www-form-urlencoded"
        }
        
        async with self.session.post(
            auth_url, 
            data=auth_data, 
            headers=headers
        ) as response:
            response.raise_for_status()
            data = await response.json()
            self._auth_token = data["access_token"]
    
    async def generate(self, prompt: str, **kwargs) -> ChatCompletion:
        """Асинхронная генерация ответа"""
        await self.setup_session()
        
        if not self._auth_token:
            await self._authenticate()
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._auth_token}",
            "Content-Type": "application/json",
            **self.config.headers
        }
        
        messages = self._prepare_messages(
            prompt, 
            kwargs.get('system_prompt', self.config.system_prompt)
        )
        
        payload = {
            "model": kwargs.get('model', self.config.model) or "GigaChat",
            "messages": messages,
            "temperature": kwargs.get('temperature', self.config.temperature),
            "max_tokens": kwargs.get('max_tokens', self.config.max_tokens),
            "stream": False,
            **self.config.extra_params
        }
        
        async with self.session.post(
            url, 
            json=payload, 
            headers=headers
        ) as response:
            response.raise_for_status()
            data = await response.json()
            
            return ChatCompletion(
                content=data["choices"][0]["message"]["content"],
                model=data.get("model", ""),
                usage=data.get("usage", {}),
                finish_reason=data["choices"][0].get("finish_reason", "stop")
            )
    
    async def generate_stream(
        self, 
        prompt: str, 
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Асинхронная потоковая генерация для GigaChat"""
        await self.setup_session()
        
        if not self._auth_token:
            await self._authenticate()
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._auth_token}",
            "Content-Type": "application/json",
            **self.config.headers
        }
        
        messages = self._prepare_messages(
            prompt, 
            kwargs.get('system_prompt', self.config.system_prompt)
        )
        
        payload = {
            "model": kwargs.get('model', self.config.model) or "GigaChat",
            "messages": messages,
            "temperature": kwargs.get('temperature', self.config.temperature),
            "max_tokens": kwargs.get('max_tokens', self.config.max_tokens),
            "stream": True,
            **self.config.extra_params
        }
        
        async with self.session.post(
            url, 
            json=payload, 
            headers=headers
        ) as response:
            response.raise_for_status()
            
            async for line in response.content:
                if line:
                    line_text = line.decode('utf-8').strip()
                    if line_text.startswith("data: "):
                        data = line_text[6:]  # Убираем "data: "
                        if data != "[DONE]":
                            try:
                                chunk = json.loads(data)
                                if "choices" in chunk and chunk["choices"]:
                                    delta = chunk["choices"][0].get("delta", {})
                                    if "content" in delta:
                                        yield delta["content"]
                            except json.JSONDecodeError:
                                continue


class AsyncOpenAIClient(BaseAsyncLLMClient):
    """Асинхронный клиент для OpenAI API"""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self.base_url = config.base_url or "https://api.openai.com/v1"
        
    async def generate(self, prompt: str, **kwargs) -> ChatCompletion:
        await self.setup_session()
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            **self.config.headers
        }
        
        messages = self._prepare_messages(
            prompt,
            kwargs.get('system_prompt', self.config.system_prompt)
        )
        
        payload = {
            "model": kwargs.get('model', self.config.model) or "gpt-3.5-turbo",
            "messages": messages,
            "temperature": kwargs.get('temperature', self.config.temperature),
            "max_tokens": kwargs.get('max_tokens', self.config.max_tokens),
            **self.config.extra_params
        }
        
        async with self.session.post(
            url, 
            json=payload,
            headers=headers
        ) as response:
            response.raise_for_status()
            data = await response.json()
            
            return ChatCompletion(
                content=data["choices"][0]["message"]["content"],
                model=data.get("model", ""),
                usage=data.get("usage", {}),
                finish_reason=data["choices"][0].get("finish_reason", "stop")
            )
    
    async def generate_stream(
        self, 
        prompt: str, 
        **kwargs
    ) -> AsyncGenerator[str, None]:
        await self.setup_session()
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            **self.config.headers
        }
        
        messages = self._prepare_messages(
            prompt,
            kwargs.get('system_prompt', self.config.system_prompt)
        )
        
        payload = {
            "model": kwargs.get('model', self.config.model) or "gpt-3.5-turbo",
            "messages": messages,
            "temperature": kwargs.get('temperature', self.config.temperature),
            "max_tokens": kwargs.get('max_tokens', self.config.max_tokens),
            "stream": True,
            **self.config.extra_params
        }
        
        async with self.session.post(
            url, 
            json=payload,
            headers=headers
        ) as response:
            response.raise_for_status()
            
            async for line in response.content:
                if line:
                    line_text = line.decode('utf-8').strip()
                    if line_text.startswith("data: "):
                        data = line_text[6:]  # Убираем "data: "
                        if data != "[DONE]":
                            try:
                                chunk = json.loads(data)
                                if "choices" in chunk and chunk["choices"]:
                                    delta = chunk["choices"][0].get("delta", {})
                                    if "content" in delta:
                                        yield delta["content"]
                            except json.JSONDecodeError:
                                continue


class AsyncAnthropicClient(BaseAsyncLLMClient):
    """Асинхронный клиент для Anthropic Claude API"""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self.base_url = config.base_url or "https://api.anthropic.com/v1"
        
    async def generate(self, prompt: str, **kwargs) -> ChatCompletion:
        await self.setup_session()
        
        url = f"{self.base_url}/messages"
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            **self.config.headers
        }
        
        system_prompt = kwargs.get('system_prompt', self.config.system_prompt)
        messages = [{"role": "user", "content": prompt}]
        
        payload = {
            "model": kwargs.get('model', self.config.model) or "claude-3-haiku-20240307",
            "messages": messages,
            "max_tokens": kwargs.get('max_tokens', self.config.max_tokens),
            "temperature": kwargs.get('temperature', self.config.temperature),
            **self.config.extra_params
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        async with self.session.post(
            url,
            json=payload,
            headers=headers
        ) as response:
            response.raise_for_status()
            data = await response.json()
            
            return ChatCompletion(
                content=data["content"][0]["text"],
                model=data.get("model", ""),
                usage={
                    "input_tokens": data.get("usage", {}).get("input_tokens", 0),
                    "output_tokens": data.get("usage", {}).get("output_tokens", 0)
                },
                finish_reason=data.get("stop_reason", "stop")
            )
    
    async def generate_stream(
        self, 
        prompt: str, 
        **kwargs
    ) -> AsyncGenerator[str, None]:
        await self.setup_session()
        
        url = f"{self.base_url}/messages"
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            **self.config.headers
        }
        
        system_prompt = kwargs.get('system_prompt', self.config.system_prompt)
        messages = [{"role": "user", "content": prompt}]
        
        payload = {
            "model": kwargs.get('model', self.config.model) or "claude-3-haiku-20240307",
            "messages": messages,
            "max_tokens": kwargs.get('max_tokens', self.config.max_tokens),
            "temperature": kwargs.get('temperature', self.config.temperature),
            "stream": True,
            **self.config.extra_params
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        async with self.session.post(
            url,
            json=payload,
            headers=headers
        ) as response:
            response.raise_for_status()
            
            async for line in response.content:
                if line:
                    line_text = line.decode('utf-8').strip()
                    if line_text.startswith("data: "):
                        data = line_text[6:]  # Убираем "data: "
                        if data != "[DONE]":
                            try:
                                chunk = json.loads(data)
                                if chunk.get("type") == "content_block_delta":
                                    if chunk.get("delta", {}).get("type") == "text_delta":
                                        yield chunk["delta"]["text"]
                            except json.JSONDecodeError:
                                continue


class AsyncLLMFactory:
    """Фабрика для создания асинхронных клиентов LLM"""
    
    _clients = {
        ModelProvider.GIGACHAT: AsyncGigaChatClient,
        ModelProvider.OPENAI: AsyncOpenAIClient,
        ModelProvider.ANTHROPIC: AsyncAnthropicClient,
    }
    
    @classmethod
    def register_client(cls, provider: ModelProvider, client_class):
        """Регистрация нового клиента"""
        cls._clients[provider] = client_class
    
    @classmethod
    def create_client(cls, config: LLMConfig) -> BaseAsyncLLMClient:
        """Создание клиента на основе конфигурации"""
        if config.provider not in cls._clients:
            raise ValueError(f"Unsupported provider: {config.provider}")
        
        return cls._clients[config.provider](config)


# Универсальный менеджер контекста
@asynccontextmanager
async def get_llm_client(config: LLMConfig):
    """Контекстный менеджер для автоматического управления сессией"""
    client = AsyncLLMFactory.create_client(config)
    try:
        await client.setup_session()
        yield client
    finally:
        await client.close_session()


# Основной класс для удобного использования
class AsyncUniversalLLM:
    """Универсальный асинхронный клиент для работы с разными LLM"""
    
    def __init__(
        self,
        provider: Union[str, ModelProvider] = ModelProvider.OPENAI,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ):
        if isinstance(provider, str):
            provider = ModelProvider(provider.lower())
        
        # Установка моделей по умолчанию для каждого провайдера
        default_models = {
            ModelProvider.GIGACHAT: "GigaChat",
            ModelProvider.OPENAI: "gpt-3.5-turbo",
            ModelProvider.ANTHROPIC: "claude-3-haiku-20240307",
        }
        
        self.config = LLMConfig(
            provider=provider,
            api_key=api_key or "",
            base_url=base_url,
            model=model or default_models.get(provider, ""),
            **kwargs
        )
        
        self._client: Optional[BaseAsyncLLMClient] = None
        
    async def __aenter__(self):
        self._client = AsyncLLMFactory.create_client(self.config)
        await self._client.setup_session()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._client:
            await self._client.close_session()
    
    async def chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Основной метод для чата"""
        if not self._client:
            async with get_llm_client(self.config) as client:
                result = await client.generate(
                    prompt,
                    system_prompt=system_prompt,
                    **kwargs
                )
                return result.content
        else:
            result = await self._client.generate(
                prompt,
                system_prompt=system_prompt,
                **kwargs
            )
            return result.content
    
    async def chat_with_history(
        self,
        messages: List[Message],
        **kwargs
    ) -> str:
        """Чат с историей сообщений"""
        if not self._client:
            async with get_llm_client(self.config) as client:
                result = await client.chat(messages, **kwargs)
                return result.content
        else:
            result = await self._client.chat(messages, **kwargs)
            return result.content
    
    async def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Потоковая генерация"""
        if not self._client:
            async with get_llm_client(self.config) as client:
                async for chunk in client.generate_stream(
                    prompt,
                    system_prompt=system_prompt,
                    **kwargs
                ):
                    yield chunk
        else:
            async for chunk in self._client.generate_stream(
                prompt,
                system_prompt=system_prompt,
                **kwargs
            ):
                yield chunk


# Примеры использования
async def example_single_request():
    """Пример одиночного запроса"""
    # Конфигурация для GigaChat
    config = LLMConfig(
        provider=ModelProvider.GIGACHAT,
        api_key="your_gigachat_api_key",
        model="GigaChat",
        temperature=0.7
    )
    
    async with get_llm_client(config) as client:
        result = await client.generate("Привет! Как дела?")
        print(f"Ответ: {result.content}")
        print(f"Использовано токенов: {result.usage}")


async def example_universal_client():
    """Пример использования универсального клиента"""
    # Легкое переключение между провайдерами
    providers = [
        # (ModelProvider.GIGACHAT, "your_gigachat_key", "GigaChat"),
        (ModelProvider.OPENAI, "your_openai_key", "gpt-3.5-turbo"),
        (ModelProvider.ANTHROPIC, "your_anthropic_key", "claude-3-haiku-20240307"),
    ]
    
    for provider, api_key, model in providers:
        print(f"\n=== Используем {provider.value} ===")
        
        try:
            async with AsyncUniversalLLM(
                provider=provider,
                api_key=api_key,
                model=model,
                temperature=0.7,
                max_tokens=500
            ) as llm:
                
                # Обычный запрос
                response = await llm.chat(
                    "Напиши короткое стихотворение о Python",
                    system_prompt="Ты - поэт-программист"
                )
                print(f"Ответ: {response}")
                
                # Потоковая генерация
                print("\nПотоковая генерация:")
                full_response = []
                async for chunk in llm.stream("Расскажи о преимуществах Python"):
                    print(chunk, end="", flush=True)
                    full_response.append(chunk)
                    
        except Exception as e:
            print(f"Ошибка с {provider.value}: {e}")


async def example_multiple_requests():
    """Пример нескольких параллельных запросов"""
    configs = [
        LLMConfig(
            provider=ModelProvider.OPENAI,
            api_key="your_openai_key1",
            model="gpt-3.5-turbo",
            temperature=0.7
        ),
        LLMConfig(
            provider=ModelProvider.OPENAI,
            api_key="your_openai_key2",
            model="gpt-3.5-turbo",
            temperature=0.9
        ),
    ]
    
    prompts = [
        "Что такое искусственный интеллект?",
        "Объясни машинное обучение простыми словами",
        "Какие есть типы нейронных сетей?"
    ]
    
    async def process_prompt(config: LLMConfig, prompt: str):
        async with get_llm_client(config) as client:
            result = await client.generate(prompt)
            return result.content
    
    # Создаем задачи для параллельного выполнения
    tasks = []
    for i, config in enumerate(configs):
        for j, prompt in enumerate(prompts):
            task = process_prompt(config, prompt)
            tasks.append((f"Client {i}, Prompt {j}", task))
    
    # Запускаем все задачи параллельно
    for name, task in tasks:
        result = await task
        print(f"\n{name}:\n{result[:100]}...")


async def example_chat_with_history():
    """Пример чата с историей"""
    async with AsyncUniversalLLM(
        provider=ModelProvider.OPENAI,
        api_key="your_openai_key",
        model="gpt-3.5-turbo"
    ) as llm:
        
        # Создаем историю диалога
        messages = [
            Message(role="system", content="Ты - помощник по программированию."),
            Message(role="user", content="Что такое Python?"),
            Message(role="assistant", content="Python - это язык программирования."),
            Message(role="user", content="А для чего его используют?")
        ]
        
        response = await llm.chat_with_history(messages)
        print(f"Ответ: {response}")
        
        # Добавляем ответ в историю
        messages.append(Message(role="assistant", content=response))
        messages.append(Message(role="user", content="Расскажи подробнее о Django"))
        
        # Следующий запрос с учетом всей истории
        response = await llm.chat_with_history(messages)
        print(f"\nСледующий ответ: {response}")


# Декоратор для кэширования
import hashlib
from functools import wraps
from typing import Callable

def async_cache(maxsize: int = 128):
    """Асинхронный декоратор кэширования"""
    cache = {}
    
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Создаем ключ кэша на основе аргументов
            key_parts = [str(arg) for arg in args]
            key_parts.extend([f"{k}:{v}" for k, v in sorted(kwargs.items())])
            key = hashlib.md5("|".join(key_parts).encode()).hexdigest()
            
            if key in cache:
                return cache[key]
            
            result = await func(*args, **kwargs)
            
            if len(cache) >= maxsize:
                # Удаляем первый элемент (самый старый)
                cache.pop(next(iter(cache)))
            
            cache[key] = result
            return result
        
        return wrapper
    
    return decorator


# Кэшированный клиент
class CachedAsyncLLM:
    """Асинхронный LLM клиент с кэшированием"""
    
    def __init__(self, client: AsyncUniversalLLM):
        self.client = client
        self.cache = {}
    
    @async_cache(maxsize=100)
    async def chat_cached(self, prompt: str, **kwargs) -> str:
        """Кэшированный запрос"""
        return await self.client.chat(prompt, **kwargs)


# Основная функция для запуска примеров
async def main():
    # print("=== Пример 1: Одиночный запрос ===")
    # await example_single_request()
    
    # print("\n=== Пример 2: Универсальный клиент ===")
    # await example_universal_client()
    
    # print("\n=== Пример 3: Чат с историей ===")
    # await example_chat_with_history()
    
    # print("\n=== Пример 4: Кэширование ===")
    # llm = AsyncUniversalLLM(
    #     provider=ModelProvider.OPENAI,
    #     api_key="your_openai_key",
    #     model="gpt-3.5-turbo"
    # )
    
    # cached_llm = CachedAsyncLLM(llm)
    
    # # Первый запрос - будет кэширован
    # response1 = await cached_llm.chat_cached("Что такое Python?")
    # print(f"Первый запрос: {response1[:50]}...")
    
    # # Второй запрос с теми же параметрами - будет взят из кэша
    # response2 = await cached_llm.chat_cached("Что такое Python?")
    # print(f"Второй запрос (из кэша): {response2[:50]}...")
    config = LLMConfig
    config.api_key = "2ec56d93-a529-4780-8a78-0cf7d2c2463f"
    client = AsyncGigaChatClient()
    result = client.generate("расскажи о себе")
    print(result)


if __name__ == "__main__":
    # Запуск асинхронного кода
    asyncio.run(main())