from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent

class WeatherResponse(BaseModel):
  condition: str = Field(description="Weather condition of the city")

@tool
def WeatherResponseTool(condition: str) -> WeatherResponse:
  """Converts the WeatherResponse as a structured output"""
  return WeatherResponse(condition=condition)

def get_weather(city: str) -> str:
  """Get weather for a given city"""
  return f"It's always sunny in {city}"

model = init_chat_model(
  # LMStudio model name
  model="unsloth/gpt-oss-20b",
  # tells LangChain endpoint follows OpenAI standards
  model_provider="openai",
  base_url="http://127.0.0.1:1234/v1",
  api_key="NOT_REQUIRED",
  # Provides deterministic answers every time
  temperature=0
)

agent = create_react_agent(
  model=model,
  tools=[WeatherResponseTool, get_weather],
  # Below gives Structured Output
  response_format=WeatherResponse
)

# Run the agent
response = agent.invoke(
  {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
)

print(response["structured_response"])
