#!/usr/bin/env python3
"""Draw device/icon.png (256 px) in the overlay's style: a bag in a red square frame."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hud import BLUE, INK, RED, WHITE, _bgra  # noqa: E402

S = 256
img = np.zeros((S, S, 4), np.uint8)
cv2.rectangle(img, (16, 16), (S - 17, S - 17), _bgra(WHITE), -1)
cv2.rectangle(img, (16, 16), (S - 17, S - 17), _bgra(INK, 0.15), 2)
# red square frame (filled squares, so the corners stay square)
cv2.rectangle(img, (59, 61), (197, 217), _bgra(RED), -1)
cv2.rectangle(img, (69, 71), (187, 207), _bgra(WHITE), -1)
# suitcase: body and handle
cv2.rectangle(img, (88, 108), (168, 188), _bgra(BLUE), -1)
cv2.rectangle(img, (106, 82), (150, 108), _bgra(BLUE), -1)
cv2.rectangle(img, (116, 92), (140, 108), _bgra(WHITE), -1)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "device", "icon.png")
cv2.imwrite(out, img)
print(out)
