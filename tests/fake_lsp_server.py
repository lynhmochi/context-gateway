"""Stand-in language server used by the session-lifecycle tests (no pylsp needed).

It logs every message as "<pid> <method> [detail]" to $FAKE_LSP_LOG and answers a references/definition request with one
location whose line is the number of lines of the text it was last sent for that document, so a test can tell whether
the gateway sent the current file. $FAKE_LSP_DIE_AFTER=N makes the process exit during its Nth references request."""

from __future__ import annotations

import json
import os
import sys

log = open(os.environ["FAKE_LSP_LOG"], "a", encoding="utf-8")  # noqa: SIM115 - lives as long as the process
die_after = int(os.environ.get("FAKE_LSP_DIE_AFTER", "0"))
docs: dict[str, str] = {}
served = 0
stdin, stdout = sys.stdin.buffer, sys.stdout.buffer


def record(*parts: object) -> None:
    log.write(" ".join(str(p) for p in (os.getpid(), *parts)) + "\n")
    log.flush()


def send(msg: dict) -> None:
    body = json.dumps({"jsonrpc": "2.0", **msg}).encode()
    stdout.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    stdout.flush()


while True:
    length = None
    while True:
        header = stdin.readline()
        if not header:
            record("stdin-eof")
            sys.exit(0)
        header = header.strip()
        if not header:
            break
        name, _, value = header.decode().partition(":")
        if name.lower() == "content-length":
            length = int(value)
    msg = json.loads(stdin.read(length))
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "textDocument/didOpen":
        doc = params["textDocument"]
        docs[doc["uri"]] = doc["text"]
        record(method, doc["version"], len(doc["text"].splitlines()))
    elif method == "textDocument/didClose":
        docs.pop(params["textDocument"]["uri"], None)
        record(method)
    elif method in ("textDocument/references", "textDocument/definition"):
        served += 1
        record(method, served)
        if die_after and served >= die_after:
            sys.exit(3)
        uri = params["textDocument"]["uri"]
        if uri not in docs:
            send({"id": msg["id"], "error": {"code": -32602, "message": "document is not open"}})
        else:
            line = len(docs[uri].splitlines()) - 1
            send({"id": msg["id"], "result": [{"uri": uri, "range": {"start": {"line": line, "character": 0}}}]})
    elif method == "initialize":
        record(method)
        send({"id": msg["id"], "result": {"capabilities": {}}})
    elif method == "shutdown":
        record(method)
        send({"id": msg["id"], "result": None})
    elif method == "exit":
        record(method)
        sys.exit(0)
    elif "id" in msg:
        send({"id": msg["id"], "result": None})
