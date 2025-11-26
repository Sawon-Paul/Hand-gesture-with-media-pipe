import cv2
import mediapipe as mp
import time

# --- DROIDCAM CONFIGURATION ---
# IMPORTANT: DroidCam typically uses an HTTP address for its stream.
# Check your DroidCam app for the exact URL. It usually looks like this:
DROIDCAM_IP = "192.168.68.101"
DROIDCAM_PORT = "4747"
# This URL format is common for DroidCam's mobile stream
DROIDCAM_URL = f"http://{DROIDCAM_IP}:{DROIDCAM_PORT}/video"
# ------------------------------

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

def count_fingers(hand_landmarks, hand_label):
    """
    Counts the number of fingers that are 'up'.
    Returns the count and a status list for each finger.
    """
    # Landmark IDs for finger tips
    finger_tips = [8, 12, 16, 20]
    # Landmark IDs for lower joints (to compare against tips)
    finger_pips = [6, 10, 14, 18]
    
    count = 0
    
    # 1. Handle the 4 fingers (Index, Middle, Ring, Pinky)
    # In image coordinates, Y decreases as you go UP.
    # So if Tip_Y < Pip_Y, the finger is raised.
    for tip, pip in zip(finger_tips, finger_pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            count += 1
            
    # 2. Handle the Thumb (ID 4)
    # Thumb motion is largely horizontal, so we check X coordinates usually.
    # Logic differs for Left vs Right hand due to direction.
    thumb_tip = 4
    thumb_ip = 3
    
    # Note: 'Right' label in MediaPipe refers to the person's right hand,
    # which appears on the Left side of the screen if not flipped.
    if hand_label == 'Right': 
        # For right hand, thumb tip should be to the left of the knuckle (smaller X)
        if hand_landmarks.landmark[thumb_tip].x < hand_landmarks.landmark[thumb_ip].x:
            count += 1
    else: # Left Hand
        # For left hand, thumb tip should be to the right of the knuckle (larger X)
        if hand_landmarks.landmark[thumb_tip].x > hand_landmarks.landmark[thumb_ip].x:
            count += 1
            
    return count

def main():
    # Open Webcam using DroidCam URL
    cap = cv2.VideoCapture(DROIDCAM_URL)
    
    # Initialize variables for FPS calculation
    prev_time = 0
    curr_time = 0

    print(f"Connecting to DroidCam at {DROIDCAM_URL}...")
    print("Starting Gesture Detection... Press 'q' to quit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame (Check DroidCam connection).")
            # If DroidCam disconnects, it might send empty frames repeatedly.
            # Adding a small sleep prevents CPU spike.
            time.sleep(0.1)
            continue

        # Flip the frame horizontally for a later selfie-view display
        # and convert the BGR image to RGB.
        image = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        
        # Process the image and detect hands
        results = hands.process(image)

        # Draw the hand annotations on the image.
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        detected_stop = False

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get Hand Label (Left or Right)
                # results.multi_handedness might be None in edge cases, so we check
                hand_label = "Right"
                if results.multi_handedness:
                    label_idx = results.multi_handedness[idx].classification[0].index
                    # 0 usually maps to Left, 1 to Right in updated MediaPipe versions, 
                    # but checks can be done via label name too:
                    hand_label = results.multi_handedness[idx].classification[0].label

                # Draw landmarks
                mp_drawing.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Check Gesture
                fingers_up = count_fingers(hand_landmarks, hand_label)
                
                # If 4 or 5 fingers are up, we consider it a "Stop" or "Raise Hand" gesture
                if fingers_up >= 4:
                    detected_stop = True

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # Display Logic
        if detected_stop:
            # Draw a Red Rectangle and "STOP" text
            cv2.rectangle(image, (0, 0), (640, 80), (0, 0, 255), -1)
            cv2.putText(image, 'STOP DETECTED', (150, 55), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
            print("Action: STOP") # Console output for logic triggers
        else:
            # Optional: Green bar for "Go" or normal state
            cv2.rectangle(image, (0, 0), (640, 40), (0, 255, 0), -1)
            cv2.putText(image, 'SAFE / GO', (240, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)
            
        # Display FPS on screen (Blue text)
        cv2.putText(image, f'FPS: {int(fps)}', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow('Pedestrian Hand Gesture Detection', image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()