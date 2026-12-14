"""One-shot localhost receiver: accepts a single POST and writes it to a file.

Bound to 127.0.0.1 only. Answers the CORS / Private Network Access preflight a
page on mister.mundodeportivo.com sends before it may reach localhost, accepts
one POST, writes the body to the path given on the command line, and exits.
"""

import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

OUT = sys.argv[1]
ORIGIN = "https://mister.mundodeportivo.com"


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_POST(self):
        if self.headers.get("Origin") != ORIGIN:
            self.send_response(403)
            self.end_headers()
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with open(OUT, "wb") as f:
            f.write(body)
        self.send_response(200)
        self._cors()
        self.end_headers()
        self.wfile.write(f"saved {len(body)} bytes".encode())
        self.server.done = True


server = HTTPServer(("127.0.0.1", 8765), Handler)
server.done = False
server.timeout = 300
while not server.done:
    server.handle_request()
print("received", OUT)
