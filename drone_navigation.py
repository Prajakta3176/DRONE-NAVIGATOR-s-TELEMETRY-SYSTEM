"""
---------------------------------------------------------
PROJECT: Drone Navigator's Telemetry System
TITLE  : Object Detection for Rescue Operations
AUTHOR : Prajakta Mondhe
MODEL  : YOLOv8n.pt
---------------------------------------------------------
"""


import cv2
import numpy as np
import time
from ultralytics import YOLO


model = YOLO("yolov8n.pt") 



def process_drone_feed(source):

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Error opening video source")
        return

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break


        frame = cv2.resize(frame, (640, 640))

        height, width, _ = frame.shape


        results = model(frame)


        for r in results:
            boxes = r.boxes

            for box in boxes:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Confidence score
                conf = float(box.conf[0])


                if conf < 0.6:
                    continue

                center_x = (x1 + x2) // 2

                # Middle 20% region
                left_bound = int(width * 0.4)
                right_bound = int(width * 0.6)

                if left_bound < center_x < right_bound:
                    color = (0, 0, 255)      # RED
                    status = "TARGET LOCKED"
                else:
                    color = (0, 255, 0)      # GREEN
                    status = "SCANNING"


                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


                box_height = y2 - y1
                if box_height != 0:
                    distance = int(1000 / box_height)
                else:
                    distance = 0

                cv2.putText(frame,
                            f"{status} | Conf:{conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2)

                cv2.putText(frame,
                            f"Distance:{distance}",
                            (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 2)


        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time

        cv2.putText(frame,
                    f"FPS: {int(fps)}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2)

        # HUD Title
        cv2.putText(frame,
                    "DRONE NAVIGATION SYSTEM",
                    (150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2)


        cv2.imshow("Drone HUD Feed", frame)


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


    cap.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":

    # 0 = Webcam
    process_drone_feed(0)