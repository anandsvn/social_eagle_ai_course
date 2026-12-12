import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="FastAPI Learning Flow")

DATA_FILE = Path(__file__).resolve().parent / "guestbook.json"


def load_entries() -> list[dict]:
    if not DATA_FILE.exists():
        return []
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def save_entries(entries: list[dict]) -> None:
    DATA_FILE.write_text(json.dumps(entries, indent=2), encoding="utf-8")


class GuestbookEntry(BaseModel):
    name: str
    message: str


# 1. Basic GET endpoint
@app.get("/")
def read_root():
    return {
        "Hello": "World",
        "tip": "Open /docs in your browser or test endpoints in Postman!",
    }


# 2. Path parameter (/greet/Anandha) + optional Query parameter (?excited=true)
@app.get("/greet/{name}")
def greet(name: str, excited: bool = False):
    greeting = f"Hello, {name}!" if excited else f"Hello, {name}"
    return {"greeting": greeting}


# 3. GET all entries with optional Query parameter (?name=Alice)
@app.get("/guestbook")
def list_entries(name: str | None = None):
    entries = load_entries()
    if name:
        filtered = [e for e in entries if e["name"].lower() == name.lower()]
        return {"count": len(filtered), "entries": filtered}
    return {"count": len(entries), "entries": entries}


# 4. POST with a JSON Request Body (saved to guestbook.json)
@app.post("/guestbook", status_code=201)
def create_entry(entry: GuestbookEntry):
    entries = load_entries()
    next_id = max((e["id"] for e in entries), default=0) + 1
    new_entry = {"id": next_id, "name": entry.name, "message": entry.message}
    entries.append(new_entry)
    save_entries(entries)
    return {"created": new_entry}


# 5. GET single entry by Path parameter + 404 error handling
@app.get("/guestbook/{entry_id}")
def get_entry(entry_id: int):
    for entry in load_entries():
        if entry["id"] == entry_id:
            return entry
    raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found")


# 6. DELETE an entry by Path parameter (saved to guestbook.json)
@app.delete("/guestbook/{entry_id}")
def delete_entry(entry_id: int):
    entries = load_entries()
    for index, entry in enumerate(entries):
        if entry["id"] == entry_id:
            removed = entries.pop(index)
            save_entries(entries)
            return {"deleted": removed}
    raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found")
