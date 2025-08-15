from pydantic import BaseModel, SecretStr
from langchain_openai import ChatOpenAI
# Below is required for setting up Prompt template
from langchain_core.prompts import ChatPromptTemplate
# Below is required for Structured Output
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor

import re

# If we want to connect to Anthropic we can 
# use the below client
# from langchain_anthropic import ChatAnthropic

import config
from tools import search_tool, wiki_tool, save_tool


# Test
# response = llm.invoke("What is the meaning of life?")
# print(response)

# Prompt Template
# This is where we specify what we want the Agent
# to do.

# Structure Output / Models
# Define a simple Python class which will specify
# the type of content that we want our LLM to 
# generate

# We will then give LLM a prompt, and then tell it
# that as part of your response generate it using
# this schema or this model

# Here we specify all of the outputs we
# need as output from the LLM call
class ResearchResponse(BaseModel):
  topic: str
  summary: str
  sources: list[str]
  tools_used: list[str]

llm = ChatOpenAI(
  model=config.OPENAI_MODEL_NAME,
  base_url=config.OPENAI_BASE_URL,
  api_key=SecretStr(config.API_KEY)
)

# Takes LLM output and parses it with 
# the Pydantic class
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
  [
    # Information to the LLM to let it know what
    # its supposed to be doing

    # The last line is very important, this makes sure
    # LLM does not generate tokens which will never be
    # used and rake up bills.

    # {format_instructions} is filled using .partial()
    # {chat_history} and {agent_scratchpad} is filled in by the
    # AgentExecutor.
    # {query} is something that we need to fill in when invoking
    # the agent.
    (
      "system",
      """
      You are a research assistant who will help generate
      a research paper. Answer the user query and use necessary tools. Wrap the output in this format and provide no other
      text \n{format_instructions}
      """
    ),
    ("placeholder", "{chat_history}"),
    # We can pass multiple prompt variables like
    # ("human", "{query} {name} ...")
    ("human", "{query}"),
    ("placeholder", "{agent_scratchpad}"),
  ]
).partial(format_instructions=parser.get_format_instructions())
# ^ Calling partial means some of the placeholders above
# will be filled, rest will not be filled

tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(
  llm=llm,
  prompt=prompt,
  tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("What can I help you research? ")
raw_response = agent_executor.invoke({
  "query": query
})

try:
  # regex to capture JSON object between first '{' and last '}'
  raw = raw_response.get("output", "")
  match = re.search(r'(\{.*\})', raw, re.DOTALL)
  if match:
      json_text = match.group(1)
      structured_response = parser.parse(json_text)
      print(structured_response)
  else:
      raise ValueError("No valid JSON found in agent output.")
except Exception as e:
   print("Error parsing response", e, "Raw Response - ", raw_response)