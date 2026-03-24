from fastapi import FastAPI
from agent.agent import run_agent

app = FastAPI()

@app.get("/ask")
def ask(query: str):
    result = run_agent(query)
    return {"result": result["output"]}