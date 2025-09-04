# %% [markdown]
# # Install necessary python libraries using pip.

# %%
# %uv pip install ultralytics easyocr

# %% [markdown]
# # Import installed python libraries

# %%
import cv2
import numpy as np
import re
import os
import easyocr
from ultralytics import YOLO
import serial

# %% [markdown]
# # Instantiate license plate recognizer model object

# %%
model = YOLO("./LP-detection.pt")

# %% [markdown]
# # Load image

# %%
img = cv2.imread("./front_car_license.jpg")

# %% [markdown]
# # Pre-process input image

# %%
img = cv2.resize(img, (640, 480))

gray_image = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
gray_image = cv2.equalizeHist(gray_image)

_, thresh = cv2.threshold(gray_image,0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
blur = cv2.medianBlur(thresh, 3)

processed = cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR)

# %% [markdown]
# # Run the model

# %%
results = model(processed)

# %% [markdown]
# # Load OCR model

# %%
reader = easyocr.Reader(['en'], gpu=False)

# %% [markdown]
# # Iterate over results

# %%
for r in results:  # iterate over results
    boxes = r.boxes.xyxy.cpu().numpy().astype(int)  # bounding boxes

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        # Crop using bounding box
        plate_crop = img[y1:y2, x1:x2]


        # Save for debugging
        cv2.imwrite(f"license_plate_{i}.jpg", plate_crop)

        # Run OCR on cropped plate
        # text = reader.readtext(plate_crop, detail=0, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")
        # print(f"Plate {i}: {text}")

# %% [markdown]
# # Scale image

# %%
h, w = plate_crop.shape[:2]
scale_factor = 3
plate_resized = cv2.resize(plate_crop, (w * scale_factor, h * scale_factor), interpolation=cv2.INTER_LINEAR)
cv2.imwrite("license_plate_scaled.jpg", plate_resized)

# %% [markdown]
# # Extract resized plate number

# %%
plate_number = reader.readtext(plate_resized, detail=0, allowlist=" ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890-", low_text=0.2)
print(plate_number)


ser = serial.Serial('/dev/ttyUSB0', 115200)
if str(plate_number[0]) == "KA 29 Z 999":
  ser.write(b"ON")