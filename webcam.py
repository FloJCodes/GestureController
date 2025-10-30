import cv2
import mediapipe as mp
import time

def main():
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    # Configure hands detection
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Initialize the webcam
    cap = cv2.VideoCapture(0)
    
    # Set the camera properties for stable 30 fps
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    # Check if camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Variables for FPS and latency calculation
    prev_frame_time = 0
    latencies = []
    
    print("Press 'q' to quit")
    print("Monitoring latency (target: <50-80 ms)...")
    
    while True:
        # Start timing for latency measurement
        start_time = time.time()
        
        # Capture frame-by-frame
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Can't receive frame")
            break
        
        # Flip the frame horizontally for a mirror view
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Hands
        results = hands.process(rgb_frame)
        
        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
        
        # Calculate end-to-end latency
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        latencies.append(latency_ms)
        
        # Keep only last 30 latency measurements for average
        if len(latencies) > 30:
            latencies.pop(0)
        
        avg_latency = sum(latencies) / len(latencies)
        
        # Calculate FPS
        new_frame_time = time.time()
        fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time != 0 else 0
        prev_frame_time = new_frame_time
        
        # Display metrics on frame
        fps_text = f"FPS: {int(fps)}"
        latency_text = f"Latency: {latency_ms:.1f} ms"
        avg_latency_text = f"Avg Latency: {avg_latency:.1f} ms"
        
        # Color code latency (green if good, yellow if OK, red if bad)
        latency_color = (0, 255, 0) if avg_latency < 50 else (0, 255, 255) if avg_latency < 80 else (0, 0, 255)
        
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, latency_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, latency_color, 2, cv2.LINE_AA)
        cv2.putText(frame, avg_latency_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, latency_color, 2, cv2.LINE_AA)
        
        # Display number of hands detected
        if results.multi_hand_landmarks:
            hands_text = f"Hands: {len(results.multi_hand_landmarks)}"
            cv2.putText(frame, hands_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (255, 255, 0), 2, cv2.LINE_AA)
        
        # Display the resulting frame
        cv2.imshow('MediaPipe Hands - Latency Monitor', frame)
        
        # Wait for 1ms and check for 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    hands.close()
    cap.release()
    cv2.destroyAllWindows()
    
    # Print final statistics
    if latencies:
        print(f"\nFinal Statistics:")
        print(f"Average Latency: {sum(latencies)/len(latencies):.1f} ms")
        print(f"Min Latency: {min(latencies):.1f} ms")
        print(f"Max Latency: {max(latencies):.1f} ms")

if __name__ == "__main__":
    main()
