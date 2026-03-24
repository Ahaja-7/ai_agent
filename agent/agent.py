from langchain.agents import initialize_agent, Tool
from langchain_community.llms import Ollama
from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import AgentAction
from typing import Dict, Any

from agent.tools import calculator, search_web


class DBLoggingCallbackHandler(BaseCallbackHandler):
    def __init__(self):
        self.current_query = None

    def on_chain_start(self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs: Any) -> Any:
        if "input" in inputs:
            self.current_query = inputs["input"]
        elif isinstance(inputs, dict) and list(inputs.values()):
            self.current_query = list(inputs.values())[0]
        else:
            self.current_query = str(inputs)

        print(f"[START] query: {self.current_query}")

    def on_agent_action(self, action: AgentAction, **kwargs: Any) -> Any:
        print(f"[ACTION] tool: {action.tool}, input: {action.tool_input}")

    def on_tool_end(self, output: str, **kwargs: Any) -> Any:
        print(f"[TOOL RESULT] {output}")

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> Any:
        if isinstance(outputs, dict) and "output" in outputs:
            response = outputs["output"]
        else:
            response = str(outputs)

        print(f"[END] result: {response}")


# Llama 모델 연결
llm = Ollama(model="llama3")

tools = [
    Tool(
        name="Calculator",
        func=calculator,
        description="수학 계산을 할 때 사용"
    ),
    Tool(
        name="Search",
        func=search_web,
        description="정보를 검색할 때 사용"
    )
]

agent = initialize_agent(
    tools,
    llm,
    agent="zero-shot-react-description",
    verbose=True,
    max_iterations=3
)


def run_agent(query: str):
    handler = DBLoggingCallbackHandler()
    return agent.invoke({"input": query}, callbacks=[handler])