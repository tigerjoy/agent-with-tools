# Tools are things that the LLM/agent can use that 
# we can either write ourselves or we can bring 
# from things like Langchain Community Hub

# Tool 1: One for looking up Wikipedia
# Tool 2: One for going to DuckDuckGo and 
# searching something
# Tool 3: Custom tool which can be any Python 
# function

from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from datetime import datetime

def save_to_txt(data: str, filename: str = "research_output.txt"):
  timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
  formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n {data}\n\n"

  with open(filename, "a", encoding="utf-8") as file:
    file.write(formatted_text)
  
  return f"Data successfully saved to {filename}"

search = DuckDuckGoSearchRun()
search_tool = Tool(
  # Names cannot have spaces either use
  # camelCase or snake_case
  name="search",
  func=search.run,
  description="Search the web for information"
)

api_wrapper = WikipediaAPIWrapper(top_k_results=5, doc_content_chars_max=100, wiki_client=None)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

save_tool = Tool(
  name="save_text_to_file",
  func=save_to_txt,
  description="Saves structured research data to a text file."
)