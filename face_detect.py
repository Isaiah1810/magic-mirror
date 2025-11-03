import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import Tuple, Union
import math
import time
from inference import oily_inference

MARGIN = 10
ROW_SIZE = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
TEXT_COLOR = (255, 0, 0)

def _normalized_to_pixel_coordinates(normalized_x: float, normalized_y: float,
                                     image_width: int, image_height: int) -> Union[None, Tuple[int, int]]:
    def is_valid_normalized_value(value: float) -> bool:
        return (value > 0 or math.isclose(0, value)) and (value < 1 or math.isclose(1, value))

    if not (is_valid_normalized_value(normalized_x) and is_valid_normalized_value(normalized_y)):
        return None

    x_px = min(math.floor(normalized_x * image_width), image_width - 1)
    y_px = min(math.floor(normalized_y * image_height), image_height - 1)
    return x_px, y_px

def visualize(image, detection_result) -> np.ndarray:
    annotated_image = image.copy()
    height, width, _ = image.shape

    for detection in detection_result.detections:

        bbox = detection.bounding_box
        start_point = bbox.origin_x, bbox.origin_y
        end_point = bbox.origin_x + bbox.width, bbox.origin_y + bbox.height
        cv2.rectangle(annotated_image, start_point, end_point, TEXT_COLOR, 3)

        for keypoint in detection.keypoints:
            keypoint_px = _normalized_to_pixel_coordinates(keypoint.x, keypoint.y, width, height)
            if keypoint_px:
                cv2.circle(annotated_image, keypoint_px, 2, (0, 255, 0), 2)

        category = detection.categories[0]
        category_name = category.category_name or ''
        probability = round(category.score, 2)
        result_text = f'{category_name} ({probability})'
        text_location = (MARGIN + bbox.origin_x, MARGIN + ROW_SIZE + bbox.origin_y)
        cv2.putText(annotated_image, result_text, text_location, cv2.FONT_HERSHEY_PLAIN,
                    FONT_SIZE, TEXT_COLOR, FONT_THICKNESS)

    return annotated_image

base_options = python.BaseOptions(model_asset_path='weights/blaze_face_short_range.tflite')
options = vision.FaceDetectorOptions(base_options=base_options)
detector = vision.FaceDetector.create_from_options(options)

cap = cv2.VideoCapture("video.mp4")
prev_time = 0
fps = 0
label = 'None'
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("no ret")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    detection_result = detector.detect(mp_image)
    if detection_result.detections:
        best_detection = max(
            detection_result.detections,
            key=lambda d: d.categories[0].score 
        )

        bbox = best_detection.bounding_box

        x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
        x = max(0, x)
        y = max(0, y)
        x2 = min(x + w, frame.shape[1])
        y2 = min(y + h, frame.shape[0])
        best_face_crop = frame[y:y2, x:x2]

        oily_result = oily_inference(best_face_crop)
        label_array = ['dry', 'normal', 'oily']
        cv2.imshow("Best Face", best_face_crop)

        cv2.rectangle(frame, (x, y), (x2, y2), (255, 0, 0), 2)
        category = best_detection.categories[0]
        label = label_array[oily_result]
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 1)


    else:
        print("No faces detected.")

    annotated_image = visualize(rgb_frame, detection_result)

    output_frame = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
    
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

    cv2.putText(output_frame, f'FPS: {fps:.2f}, label: {label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("faces", output_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
