"""Loopback-only demo. Frames are processed in memory."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).parent
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
assert not cascade.empty()

class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind):
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        files = {'/': ('index.html', 'text/html'), '/engine.js': ('engine.js','text/javascript'),
                 '/app.js': ('app.js','text/javascript'), '/results.csv': ('results.csv','text/csv')}
        for asset in ['research/index.html','vision.js','vendor/jsfeat-min.js','vendor/frontalface.js']:
            files['/'+asset] = (asset,'text/html' if asset.endswith('.html') else 'text/javascript')
        if self.path.split('?')[0] not in files:
            return self.send_error(404)
        name, kind = files[self.path.split('?')[0]]
        self.reply((ROOT / name).read_bytes(), kind+'; charset=utf-8')

    def do_POST(self):
        size = int(self.headers.get('Content-Length', 0))
        if self.path != '/detect' or not 0 < size < 2000000:
            return self.send_error(400)
        frame = cv2.imdecode(np.frombuffer(self.rfile.read(size), np.uint8), 0)
        if frame is None:
            return self.send_error(400)
        boxes = cascade.detectMultiScale(cv2.equalizeHist(frame), 1.12, 5, minSize=(36,36))
        self.reply(json.dumps(np.asarray(boxes).tolist()).encode(), 'application/json')

if __name__ == '__main__':
    HTTPServer(('127.0.0.1', 8765), Handler).serve_forever()
