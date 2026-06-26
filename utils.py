import os
import re
import tempfile
import math

import numpy as np
import cv2

from inference import UnifiedInference
import camera
import robot

# ==========================================
# Локальная модель RoboBrain 2.5
# ==========================================
LOCAL_MODEL_PATH = "/home/vildan/projects/vml-first-try/RoboBrain2.5/models"

if not os.path.exists(os.path.join(LOCAL_MODEL_PATH, "config.json")):
    print("ОШИБКА: config.json не найден в папке!")
    exit()

print("[STATUS] Loading local model weights...")
model = UnifiedInference(LOCAL_MODEL_PATH)


def send_a_request(prompt_text, image_data):
    print("[STATUS] Sending request to model... This might take a moment.")
    temp_file_path = None

    # Если на вход пришёл кадр (numpy) — сохраняем во временный .jpg
    if isinstance(image_data, np.ndarray):
        tf = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        temp_file_path = tf.name
        tf.close()
        cv2.imwrite(temp_file_path, image_data)
        image_to_send = temp_file_path
    else:
        image_to_send = image_data

    try:
        pred = model.inference(prompt_text, image_to_send, task="pointing", do_sample=False)
        return pred
    finally:
        if temp_file_path is not None and os.path.exists(temp_file_path):
            os.remove(temp_file_path)


def get_coords_for_robot(pred, img, depth_image, depth_scale, intrin):
    """
    Парсит пиксельные координаты из ответа VLM, депроецирует в 3D
    и переводит в позицию робота.
    """
    nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", str(pred))]
    if len(nums) < 2:
        print(f"[UTILS] Could not parse pixel coords from pred: {pred}")
        return None

    px_vlm, py_vlm, ang = nums[0], nums[1], nums[3]
    print(f"[UTILS] VLM pixel: x={px_vlm}, y={py_vlm}, angle={ang}")

    coord_camera = camera.pixel_to_camera_3d(
        depth_image, depth_scale, intrin, px_vlm, py_vlm, img)
    if coord_camera is None:
        return None

    print(f"[UTILS] Camera 3D coords: {coord_camera}")

    n_ang = from_1000_to_640_scale(px_vlm, py_vlm, ang)

    return robot.get_pos_from_cord(coord_camera, img, n_ang, pixel_center=[px_vlm, py_vlm])


def from_1000_to_640_scale(x, y, angle):

    width = 500
    height = 500
    distance = 10
    x2 = x
    y2 = y

    #right bottom quadrant
    if(x >= width and y >= height):
        x2 = x - distance * math.cos(angle)
        y2 = y - distance * math.sin(angle)
    
    #right top quadrant
    if(x >= width and y < height):
        x2 = x - distance * math.cos(angle)
        y2 = y + distance * math.sin(angle)
    
    #left bottom quadrant
    if(x < width and y >= height):
        x2 = x + distance * math.cos(angle)
        y2 = y - distance * math.sin(angle) 

    #left top quadrant
    if(x < width and y < height):
        x2 = x + distance * math.cos(angle)
        y2 = y + distance * math.sin(angle) 

    x = x / 1000 * 640
    y = y / 1000 * 480
    x2 = x2 / 1000 * 640
    y2 = y2 / 1000 * 480 

    new_angle = math.atan2(y2 - y, x2 - x)

    return new_angle