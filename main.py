from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

@app.get("/")
def read_root():
    return {"Status": "OK"}

@app.get("/hello/{name}")
def hello(name: str):
    return {"message": f"hi {name} 👋"}