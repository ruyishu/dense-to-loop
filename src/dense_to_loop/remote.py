"""Teacher service for splitting the 8B teacher across machines.

The reference trainer expects the teacher next to the student. When the cards
live on different hosts, the teacher runs as a small HTTP service on its own
card and the students call it with raw token ids. Scores travel as float16
full-vocabulary log-probabilities, so the loss stays the exact forward KL the
single-host path computes.
"""

import json
import struct
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from .model import generate, log_probabilities


class LocalTeacher:
    """Adapter that gives the in-process teacher the same interface as a remote one."""

    device = None

    def __init__(self, model, valid):
        self.model = model
        self.valid = valid
        self.device = model.device

    @torch.no_grad()
    def score(self, ids, left, right):
        (hidden,), _ = self.model.states(ids, depth=1)
        hidden = hidden[0, left:right]
        valid = self.valid.to(self.device)
        parts = [
            log_probabilities(self.model.head, (hidden[i:i + 1024],), valid).to(torch.float16).cpu()
            for i in range(0, hidden.size(0), 1024)
        ]
        return torch.cat(parts, dim=0) if parts else torch.empty((0, self.model.head.weight.size(0)), dtype=torch.float16)

    @torch.no_grad()
    def sample(self, prompt, eos, limit, temperature=1.0):
        return generate(self.model, prompt, self.valid.to(self.device), eos, limit, temperature)


class RemoteTeacher:
    """HTTP client for a teacher running on another host's card."""

    device = torch.device("cpu")

    def __init__(self, url, vocab, timeout=600):
        self.url = url.rstrip("/")
        self.vocab = vocab
        self.timeout = timeout

    def _post(self, path, payload):
        request = urllib.request.Request(
            self.url + path, data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=self.timeout).read()

    def score(self, ids, left, right):
        body = self._post("/score", {"ids": list(ids[0].tolist() if ids.dim() == 2 else ids.tolist()),
                                     "left": left, "right": right})
        count, vocab = struct.unpack("<ii", body[:8])
        if vocab != self.vocab:
            raise ValueError(f"Teacher vocabulary {vocab} differs from the student's {self.vocab}")
        values = torch.frombuffer(bytearray(body[8:]), dtype=torch.float16).view(count, vocab)
        return values[:right - left]

    def sample(self, prompt, eos, limit, temperature=1.0):
        answer = json.loads(self._post("/generate", {"prompt": list(prompt), "limit": limit,
                                                     "temperature": temperature,
                                                     "eos": sorted(eos)}))["answer"]
        return answer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    teacher = None
    valid = None
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def _reply(self, body, content_type="application/octet-stream"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/info":
            self._reply(json.dumps({"vocab": int(self.valid.numel()), "status": "ok"}).encode(),
                        "application/json")
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/score":
            ids = torch.tensor([payload["ids"]], dtype=torch.long)
            left, right = int(payload["left"]), int(payload["right"])
            with self.lock, torch.no_grad():
                log_probs = self.teacher.score(ids, left, right).to(torch.float16).cpu().numpy()
            header = struct.pack("<ii", log_probs.shape[0], log_probs.shape[1])
            self._reply(header + log_probs.tobytes())
        elif self.path == "/generate":
            with self.lock:
                answer = self.teacher.sample(payload["prompt"], set(payload["eos"]),
                                             payload["limit"], payload.get("temperature", 1.0))
            self._reply(json.dumps({"answer": [int(x) for x in answer]}).encode(), "application/json")
        else:
            self.send_error(404)


def serve(teacher, vocab, host, port):
    handler = type("BoundHandler", (_Handler,), {"teacher": teacher, "valid": teacher.valid,
                                                 "lock": threading.Lock()})
    server = ThreadingHTTPServer((host, port), handler)
    print(json.dumps({"teacher_server": f"{host}:{port}", "vocab": int(vocab)}), flush=True)
    server.serve_forever()
