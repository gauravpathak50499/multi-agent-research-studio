"""TraceMind backend. Run: uvicorn server:app --port 8000"""
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agents import build_reader_agent, build_search_agent, critic_chain, writer_chain

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Req(BaseModel):
    topic: str


def text(msg) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def tool_output(result) -> str:
    return "\n\n".join(text(m) for m in result["messages"] if getattr(m, "type", "") == "tool")


def ev(**data) -> str:
    return f"data: {json.dumps(data)}\n\n"


@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/research")
def research(req: Req):
    topic = req.topic.strip()

    def gen():
        step = 0
        try:
            yield ev(type="start", step=0)
            search = build_search_agent().invoke({"messages": [
                ("user", f"Find recent, reliable and detailed information about: {topic}")]})
            search_text = text(search["messages"][-1])
            yield ev(type="done", step=0)

            step = 1
            yield ev(type="start", step=1)
            reader = build_reader_agent().invoke({"messages": [(
                "user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{search_text}")]})
            scraped = text(reader["messages"][-1])
            yield ev(type="done", step=1)

            step = 2
            yield ev(type="start", step=2)
            combined = (f"SEARCH RESULTS : \n {search_text} \n\n"
                        f"DETAILED SCRAPED CONTENT : \n {scraped}")
            report = text(writer_chain.invoke({"topic": topic, "research": combined}))
            yield ev(type="done", step=2)

            step = 3
            yield ev(type="start", step=3)
            feedback = text(critic_chain.invoke({"report": report}))
            yield ev(type="done", step=3)

            yield ev(type="result", data={
                "topic": topic, "report": report, "feedback": feedback, "summary": scraped,
                "raw": tool_output(reader), "searchText": search_text,
                "sourcesRaw": tool_output(search) + "\n" + search_text})
        except Exception as exc:
            yield ev(type="error", step=step, message=f"{type(exc).__name__}: {exc}")

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})