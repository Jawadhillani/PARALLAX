from urllib.request import urlopen
import cv2
import numpy as np

url = 'http://127.0.0.1:8765'
for path in ['/', '/engine.js', '/app.js', '/results.csv']:
    assert urlopen(url + path, timeout=5).read()
frame = cv2.imencode('.jpg', np.zeros((450, 800), np.uint8))[1].tobytes()
assert urlopen(url + '/detect', frame, timeout=5).read() == b'[]'
print('Local routes and blank-frame check passed')
