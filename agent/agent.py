from langchain.agents import create_react_agent, AgentExecutor, Tool
from langchain_community.llms import Ollama
from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import AgentAction
from langchain.prompts import PromptTemplate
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


def run_agent(query: str):
    """에이전트를 실행합니다. LLM과 AgentExecutor를 함수 내부에서 초기화하여
    서버 시작 시 Ollama 연결 실패로 인한 크래시를 방지합니다."""
    handler = DBLoggingCallbackHandler()

    try:
        llm = Ollama(model="llama3").bind(stop=["\nObservation:"])
        llm = Ollama(model="llama3").bind(stop=["\nObservation:"])
        prompt = PromptTemplate.from_template(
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
Thought:{agent_scratchpad}""")

        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            max_iterations=10,  # 3 → 10으로 증가
            max_execution_time=30,  # 30초 시간 제한 추가
            handle_parsing_errors=True,
            early_stopping_method="generate"  # 한계 도달 시 강제로 Final Answer 생성
        )

        return agent_executor.invoke(
            {"input": query},
            config={"callbacks": [handler]}
        )

    except Exception as e:
        print(f"[ERROR] 에이전트 실행 중 오류 발생: {e}")
        return {"output": f"에이전트 오류: {str(e)}"}