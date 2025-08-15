from pydantic import BaseModel, SecretStr
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor
import config
from tools import search_tool, wiki_tool, save_tool

# ============================================================================
# SOLUTION 1: Use create_tool_calling_agent (RECOMMENDED)
# This works better with modern LLMs and structured output
# ============================================================================

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# Regular LLM for tool calling agent
llm = ChatOpenAI(
    model=config.OPENAI_MODEL_NAME,
    base_url=config.OPENAI_BASE_URL,
    api_key=SecretStr(config.API_KEY),
    temperature=0
)

# Tool calling agent prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system", 
        """You are a research assistant who will help generate research content. 
        Use the available tools to gather information and complete the user's request.
        
        Available tools: {tools}
        
        Be thorough in your research and provide detailed, accurate information."""
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

# Build tool calling agent
tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=10
)

# ============================================================================
# SOLUTION 2: Fixed ReAct Agent (if you specifically need ReAct format)
# ============================================================================

def create_fixed_react_agent():
    """
    Alternative ReAct implementation that handles the message formatting correctly
    """
    from langchain.agents.format_scratchpad import format_to_openai_function_messages
    from langchain.agents.output_parsers import ReActSingleInputOutputParser
    from langchain_core.agents import AgentAction, AgentFinish
    
    # ReAct specific prompt
    react_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:"""
        ),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ])
    
    # Create agent manually to avoid the message formatting issue
    def format_scratchpad(intermediate_steps):
        """Format intermediate steps as text, not messages"""
        thoughts = ""
        for action, observation in intermediate_steps:
            thoughts += f"Action: {action.tool}\n"
            thoughts += f"Action Input: {action.tool_input}\n"
            thoughts += f"Observation: {observation}\n"
            thoughts += "Thought: "
        return thoughts
    
    # Build the agent chain manually
    agent_chain = (
        {
            "input": lambda x: x["input"],
            "agent_scratchpad": lambda x: format_scratchpad(x.get("intermediate_steps", [])),
            "tools": lambda x: "\n".join([f"{tool.name}: {tool.description}" for tool in tools]),
            "tool_names": lambda x: ", ".join([tool.name for tool in tools])
        }
        | react_prompt
        | llm
        | ReActSingleInputOutputParser()
    )
    
    return AgentExecutor(
        agent=agent_chain,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10
    )

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    query = input("What can I help you research? ")
    
    print("Choose agent type:")
    print("1. Tool Calling Agent (Recommended)")
    print("2. ReAct Agent (Fixed)")
    choice = input("Enter choice (1 or 2): ").strip()
    
    try:
        if choice == "2":
            print("Using Fixed ReAct Agent...")
            executor = create_fixed_react_agent()
        else:
            print("Using Tool Calling Agent...")
            executor = agent_executor
        
        response = executor.invoke({"input": query})
        
        print("\n" + "="*50)
        print("RESEARCH COMPLETE")
        print("="*50)
        print(f"Final Answer: {response['output']}")
        
        # Extract tools used
        tools_used = []
        if "intermediate_steps" in response:
            for step in response["intermediate_steps"]:
                if hasattr(step[0], 'tool'):
                    tools_used.append(step[0].tool)
        
        print(f"Tools Used: {tools_used}")
        
        # If you want structured output, you can post-process:
        if input("\nWould you like structured output? (y/n): ").lower() == 'y':
            structured_llm = llm.with_structured_output(ResearchResponse)
            
            structure_prompt = ChatPromptTemplate.from_messages([
                ("system", "Convert the following research output into the requested structured format."),
                ("human", "Research topic: {topic}\nResearch output: {output}\nTools used: {tools_used}")
            ])
            
            structured_chain = structure_prompt | structured_llm
            structured_result = structured_chain.invoke({
                "topic": query,
                "output": response['output'],
                "tools_used": tools_used
            })
            
            print("\nStructured Output:")
            print(structured_result)
            
    except Exception as e:
        print(f"Error occurred: {e}")
        print("\nTroubleshooting:")
        print("1. Verify tool names in tools.py match expected names")
        print("2. Check that tools return strings, not complex objects")
        print("3. Ensure config.py has valid API credentials")

if __name__ == "__main__":
    main()

# ============================================================================
# DEBUGGING FUNCTIONS
# ============================================================================

def debug_tools():
    """Debug function to check tool definitions"""
    print("\nDEBUG: Tool Information")
    print("-" * 30)
    for i, tool in enumerate(tools):
        print(f"Tool {i+1}:")
        print(f"  Name: {tool.name}")
        print(f"  Description: {tool.description}")
        if hasattr(tool, 'args_schema') and tool.args_schema:
            print(f"  Args Schema: {tool.args_schema.schema()}")
        print()

# Uncomment to debug:
# debug_tools()