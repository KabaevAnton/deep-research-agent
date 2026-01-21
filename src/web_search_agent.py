import config 
from smolagents import OpenAIModel, CodeAgent, ToolCallingAgent, WebSearchTool
from gigasmol import GigaChatSmolModel



model = GigaChatSmolModel(
    auth_data=config.LLM_API_KEY,  # Ваш ключ авторизации GigaChat API
    model_name="GigaChat-2",     # Название модели, например, "GigaChat-Pro"
    auth_scope="GIGACHAT_API_PERS"
)

agent = CodeAgent(tools=[WebSearchTool()], model=model)

# Run the agent with a task
result = agent.run("Найди инфомацию связанную с компанией НКХП которая будет использоваться инвестиционными стратегами для принятия решения о включении компании в инвест портфель")
print(result)