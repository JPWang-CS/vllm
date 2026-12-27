"""Loopback-only inference adapter for the three-letter copy task."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re

MODEL = "mini-copy"


def parse_request(payload):
    if not isinstance(payload,dict) or payload.get("model") != MODEL:
        raise ValueError("expected mini-copy")
    messages = payload.get("messages")
    if not (isinstance(messages,list) and len(messages)==1 and isinstance(messages[0],dict)
            and messages[0].get("role")=="user"):
        raise ValueError("expected one user turn")
    prompt = messages[0].get("content")
    if not isinstance(prompt,str) or not re.fullmatch("[A-H]{3}",prompt):
        raise ValueError("expected three letters A-H")
    limit = payload.get("max_tokens")
    if type(limit) is not int or not 1 <= limit <= 6:
        raise ValueError("generation budget must be 1..6")
    if (payload.get("stream",False) is not False or payload.get("temperature",0) != 0
            or payload.get("top_p",1) != 1 or payload.get("n",1) != 1):
        raise ValueError("only single greedy non-streaming generation is supported")
    return prompt,limit


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def reply(self, status, value):
        data = json.dumps(value,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path!="/v1/models":
            return self.reply(404,{"error":"unknown endpoint"})
        self.reply(200,{"data":[{"id":MODEL}]})

    def do_POST(self):
        if self.path!="/v1/chat/completions":
            return self.reply(404,{"error":"unknown endpoint"})
        try:
            size = int(self.headers.get("Content-Length","0"))
            if not 0 < size <= 16384:
                return self.reply(413,{"error":"invalid length"})
            prompt,limit = parse_request(json.loads(self.rfile.read(size)))
        except (ValueError,RecursionError):
            return self.reply(400,{"error":"invalid mini-copy input"})
        # This path sees only the prompt. The evaluator holds the target string.
        text, trace = self.server.decoder.generate(prompt,limit)
        self.reply(200,dict(model=MODEL,choices=[dict(message=dict(role="assistant",content=text),
                            finish_reason="stop" if limit==6 else "length")],
                            usage=dict(prompt_tokens=len(prompt),completion_tokens=len(text),
                                       total_tokens=len(prompt)+len(text)),mini_copy=trace))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,required=True)
    args = parser.parse_args()
    import torch
    from mini_copy import MiniCopy

    torch.set_num_threads(1)
    run = Path(os.environ["FULLNET_RUN"]).resolve(strict=True)
    config = json.loads((run/"config.json").read_text(encoding="utf-8"))
    xpu = os.environ["MINI_COPY_XPU"] or None
    scheme = os.environ["MINI_COPY_SCHEME"]
    if config["model"] != MODEL or bool(xpu) != ("xpu-rmsnorm" in config["changes"]):
        raise ValueError("model or RMSNorm route differs from the plan")
    if config["identity"]["scheme"] != scheme:
        raise ValueError("weight encoding differs from the plan")
    decoder = MiniCopy(os.environ["MINI_COPY_SOURCE"], scheme=scheme, xpu_root=xpu)
    with (run/"logs"/"mini-copy-runtime.json").open("x",encoding="utf-8") as handle:
        json.dump(dict(scheme=scheme,origins=decoder.origins,torch=torch.__version__,
                       device="cpu",xpu=bool(xpu)),handle,default=str,allow_nan=False)
    with HTTPServer(("127.0.0.1",args.port), Handler) as server:
        server.decoder = decoder
        server.serve_forever()


if __name__=="__main__":
    main()
