
# # import cv2
# # import mediapipe as mp
# # import numpy as np
# # import pandas as pd
# # import os
# # from sklearn.ensemble import RandomForestClassifier
# # import joblib

# # mp_hands = mp.solutions.hands
# # hands = mp_hands.Hands()
# # cap = cv2.VideoCapture(0)

# # labels = []
# # landmarks_data = []

# # while True:
# #     ret, frame = cap.read()
# #     frame = cv2.flip(frame, 1)
# #     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# #     result = hands.process(rgb)

# #     if result.multi_hand_landmarks:
# #         for hand_landmarks in result.multi_hand_landmarks:
# #             data = []
# #             for lm in hand_landmarks.landmark:
# #                 data.extend([lm.x, lm.y])
# #             label = input("Label for this gesture: ")
# #             landmarks_data.append(data)
# #             labels.append(label)

# #     cv2.imshow("Data Collection", frame)
# #     if cv2.waitKey(1) & 0xFF == 27:
# #         break

# # cap.release()
# # cv2.destroyAllWindows()

# # # Save data
# # df = pd.DataFrame(landmarks_data)
# # df['label'] = labels
# # df.to_csv('gesture_data.csv', index=False)

# # # Train model
# # from sklearn.model_selection import train_test_split
# # X = df.drop('label', axis=1)
# # y = df['label']
# # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# # clf = RandomForestClassifier()
# # clf.fit(X_train, y_train)
# # joblib.dump(clf, 'gesture_model.pkl')


# import cv2
# import mediapipe as mp
# import numpy as np
# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# import joblib
# import os

# # Initialize MediaPipe Hands
# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)

# # Initialize webcam
# cap = cv2.VideoCapture(0)
# if not cap.isOpened():
#     print("Error: Could not open webcam.")
#     exit()

# # Data storage
# labels = []
# landmarks_data = []

# print("Start collecting gesture data. Press 'Esc' to stop.")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Error: Could not read frame.")
#         continue

#     frame = cv2.flip(frame, 1)
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     result = hands.process(rgb)

#     if result.multi_hand_landmarks:
#         for hand_landmarks in result.multi_hand_landmarks:
#             data = []
#             for lm in hand_landmarks.landmark:
#                 data.extend([lm.x, lm.y])
            
#             if len(data) == 42:  # 21 landmarks × 2 (x, y)
#                 # Display frame with landmarks
#                 mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
#                 cv2.imshow("Data Collection", frame)
                
#                 # Prompt for label
#                 print("Enter label for this gesture (or 'skip' to ignore): ")
#                 label = input().strip()
#                 if label.lower() == 'skip':
#                     continue
#                 if label:
#                     landmarks_data.append(data)
#                     labels.append(label)
#                     print(f"Collected gesture: {label}")
#                 else:
#                     print("Empty label ignored.")

#     cv2.imshow("Data Collection", frame)
#     if cv2.waitKey(1) & 0xFF == 27:  # Press 'Esc' to exit
#         break

# # Cleanup
# cap.release()
# cv2.destroyAllWindows()
# hands.close()

# # Save data
# if landmarks_data and labels:
#     df = pd.DataFrame(landmarks_data)
#     df['label'] = labels
#     output_file = 'gesture_data.csv'
#     df.to_csv(output_file, index=False)
#     print(f"Data saved to {output_file}")
# else:
#     print("No data collected. Skipping model training.")
#     exit()

# # Train model
# try:
#     X = df.drop('label', axis=1)
#     y = df['label']
#     if len(X) < 2:
#         print("Error: Not enough data to train model.")
#         exit()

#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#     clf = RandomForestClassifier(n_estimators=100, random_state=42)
#     clf.fit(X_train, y_train)
    
#     # Evaluate model
#     train_score = clf.score(X_train, y_train)
#     test_score = clf.score(X_test, y_test)
#     print(f"Training accuracy: {train_score:.2f}")
#     print(f"Testing accuracy: {test_score:.2f}")

#     # Save model
#     joblib.dump(clf, 'gesture_model.pkl')
#     print("Model saved to gesture_model.pkl")
# except Exception as e:
#     print(f"Error during model training: {e}")

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
import joblib

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
cap = cv2.VideoCapture(0)

labels = []
landmarks_data = []

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            data = []
            for lm in hand_landmarks.landmark:
                data.extend([lm.x, lm.y])
            label = input("Label for this gesture: ")
            landmarks_data.append(data)
            labels.append(label)

    cv2.imshow("Data Collection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Save data
df = pd.DataFrame(landmarks_data)
df['label'] = labels
df.to_csv('gesture_data.csv', index=False)

# Train model
from sklearn.model_selection import train_test_split
X = df.drop('label', axis=1)
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
clf = RandomForestClassifier()
clf.fit(X_train, y_train)
joblib.dump(clf, 'gesture_model.pkl')