import cv2
import mediapipe as mp
import math

# init scale emoji
scale_factor = 1.2

# face emoji setup
mp_face_detection = mp.solutions.face_detection
try:
    emoji_img = cv2.imread('emoji.png', cv2.IMREAD_UNCHANGED)
    if emoji_img is None:
        raise FileNotFoundError("file emoji gaada")
    print("emoji udah berhasil di load")
except Exception as e:
    print(f"error loading emoji.png: {e}")
    print("pastiin 'emoji.png' ada di folder ini")
    emoji_img = None

# init modul mediapipe (hand tracking)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.5)
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# landmark id untuk jari
tip_ids = [4, 8, 12, 16, 20]

webcam = cv2.VideoCapture(0)

running = True
while running and webcam.isOpened():
    success, img = webcam.read()
    if not success:
        continue

    h, w, c = img.shape
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    hand_results = hands.process(img_rgb)
    face_results = face_detection.process(img_rgb)

    if face_results.detections and emoji_img is not None:
        for detection in face_results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x, y, face_w, face_h = int(bboxC.xmin * w), int(bboxC.ymin * h), \
                                    int(bboxC.width * w), int(bboxC.height * h)

            new_face_w, new_face_h = int(face_w * scale_factor), int(face_h * scale_factor)
            x, y = x - int((new_face_w - face_w) / 2), y - int((new_face_h - face_h) / 2)
            y_offset = int(new_face_h * 0.15)
            y = y - y_offset

            emoji_resized = cv2.resize(emoji_img, (new_face_w, new_face_h))
            alpha_channel = emoji_resized[:, :, 3] / 255.0
            inverse_alpha = 1.0 - alpha_channel

            for c_ in range(0, 3):
                if y >= 0 and y + new_face_h <= h and x >= 0 and x + new_face_w <= w:
                    roi = img[y:y + new_face_h, x:x + new_face_w]
                    roi[:, :, c_] = (alpha_channel * emoji_resized[:, :, c_] +
                                    inverse_alpha * roi[:, :, c_])

    if hand_results.multi_hand_landmarks:
        all_hands_statuses = []
        
        for hand_landmarks in hand_results.multi_hand_landmarks:
            landmarks = hand_landmarks.landmark
            
            # fist detection
            wrist_landmark = landmarks[0]
            avg_dist = 0
            for i in range(1, 5): # For index, middle, ring, pinky
                fingertip = landmarks[tip_ids[i]]
                avg_dist += math.hypot(fingertip.x - wrist_landmark.x, fingertip.y - wrist_landmark.y)
            avg_dist /= 4

            is_fist = avg_dist < 0.1
            
            if is_fist:
                finger_status = [0, 0, 0, 0, 0]
            else:
                # kalo bukan fist, pake logic finger counting biasa
                finger_status = []
                thumb_tip = landmarks[tip_ids[0]]
                palm_center = landmarks[9] 
                distance = math.hypot(thumb_tip.x - palm_center.x, thumb_tip.y - palm_center.y)
                threshold = 0.13 
                if distance > threshold:
                    finger_status.append(1)
                else:
                    finger_status.append(0)
                for i in range(1, 5):
                    if landmarks[tip_ids[i]].y < landmarks[tip_ids[i] - 3].y:
                        finger_status.append(1)
                    else:
                        finger_status.append(0)
                finger_status.reverse()

            all_hands_statuses.append(finger_status)
            
            finger_count = sum(finger_status)
            text_x, text_y = int(landmarks[0].x * w), int(landmarks[0].y * h)

            if finger_status == [0, 0, 0, 1, 1]:
                thumb_index_dist = math.hypot(landmarks[4].x - landmarks[8].x, landmarks[4].y - landmarks[8].y)
                min_dist, max_dist = 0.05, 0.20
                min_scale, max_scale = 0.5, 2.5
                scale_factor = min_scale + (thumb_index_dist - min_dist) * (max_scale - min_scale) / (max_dist - min_dist)
                cv2.putText(img, f"scale: {int(scale_factor * 100)}%", (text_x, text_y - 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            elif finger_status[3] == 1 and finger_status[2] == 1 and finger_status[1] == 0 and finger_status[0] == 0:
                scale_factor = 1.2
                cv2.putText(img, "reset scale", (text_x, text_y - 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if finger_status == [0, 0, 0, 0, 1]:
                cv2.putText(img, "jempol", (text_x, text_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if finger_status == [0, 0, 1, 0, 0]:
                cv2.putText(img, "fak", (text_x, text_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img, str(finger_count), (text_x + 30, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        if len(all_hands_statuses) == 2 and all_hands_statuses[0] == [0, 0, 0, 0, 0] and all_hands_statuses[1] == [0, 0, 0, 0, 0]:
            cv2.putText(img, "exiting...", (w // 2 - 100, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            running = False

    cv2.imshow('Hand and Face Tracker', img)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        running = False

hands.close()
face_detection.close()
webcam.release()
cv2.destroyAllWindows()