import cv2
from deepface import DeepFace
import numpy as np
import os

# --- CONFIGURATION ---
# Replace these with the paths to your own emoji images
SMILE_IMAGE = "happy_emoji.png" 
SAD_IMAGE = "sad_emoji.png"
NEUTRAL_IMAGE = "neutral_emoji.png"

cap = cv2.VideoCapture(0)

# Set display size
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# Emoji window size
EMOJI_WIDTH = 200
EMOJI_HEIGHT = 200

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def load_and_resize_emoji(emoji_path):
    """Load and resize emoji image."""
    print(f"Trying to load emoji from: {os.path.abspath(emoji_path)}")
    img = cv2.imread(emoji_path)
    if img is not None:
        print(f"Successfully loaded {emoji_path}, shape: {img.shape}")
        img = cv2.resize(img, (EMOJI_WIDTH, EMOJI_HEIGHT))
        return img
    else:
        print(f"FAILED to load {emoji_path}")
        return None

# Pre-load emojis
print("="*50)
print("Loading emoji images...")
happy_emoji = load_and_resize_emoji(SMILE_IMAGE)
sad_emoji = load_and_resize_emoji(SAD_IMAGE)
neutral_emoji = load_and_resize_emoji(NEUTRAL_IMAGE)

# Debug: Check if emojis loaded
print("="*50)
print(f"Happy emoji loaded: {happy_emoji is not None}")
print(f"Sad emoji loaded: {sad_emoji is not None}")
print(f"Neutral emoji loaded: {neutral_emoji is not None}")
print("="*50)

def overlay_emoji_on_frame(frame, emoji_img, position=(10, 10)):
    """Overlay emoji image on the frame at specified position."""
    if emoji_img is None:
        print("Warning: emoji_img is None!")
        return frame
    
    x, y = position
    h, w = emoji_img.shape[:2]
    
    # Ensure the emoji fits within the frame
    if y + h > frame.shape[0] or x + w > frame.shape[1]:
        print(f"Warning: Emoji doesn't fit! Frame: {frame.shape}, Emoji pos: ({x},{y}), size: ({w}x{h})")
        return frame
    
    # Overlay emoji (simple version - just copy it directly)
    try:
        frame[y:y+h, x:x+w] = emoji_img
        print(f"Successfully overlaid emoji at ({x}, {y})")
    except Exception as e:
        print(f"Error overlaying emoji: {e}")
    
    return frame

print("Starting emotion detection with DeepFace...")
print("Press 'q' to quit")
print("Note: First detection may take a moment to load the model...")

frame_count = 0
last_emotion_result = None
skip_frames = 5  # Analyze emotion every N frames for better performance

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    
    # Resize frame for display
    frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    
    status = "NEUTRAL 😐"
    current_emoji = neutral_emoji
    
    # Detect faces first for real-time feedback
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Only analyze emotion every N frames for performance
    if frame_count % skip_frames == 0 and len(faces) > 0:
        try:
            # Analyze emotion using DeepFace
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)
            
            if isinstance(result, list):
                result = result[0]
            
            last_emotion_result = result
            
        except Exception as e:
            pass  # Silently skip errors to avoid cluttering output
    
    # Use last successful emotion result
    if last_emotion_result is not None:
        emotions = last_emotion_result['emotion']
        dominant_emotion = last_emotion_result['dominant_emotion']
        
        # Map emotions to status and emoji
        if dominant_emotion == "happy":
            status = f"HAPPY 😊 ({emotions['happy']:.1f}%)"
            current_emoji = happy_emoji
        elif dominant_emotion == "sad":
            status = f"SAD 😢 ({emotions['sad']:.1f}%)"
            current_emoji = sad_emoji
        elif dominant_emotion == "angry":
            status = f"ANGRY 😠 ({emotions['angry']:.1f}%)"
            current_emoji = sad_emoji
        elif dominant_emotion == "surprise":
            status = f"SURPRISED 😲 ({emotions['surprise']:.1f}%)"
            current_emoji = neutral_emoji
        elif dominant_emotion == "fear":
            status = f"FEARFUL 😨 ({emotions['fear']:.1f}%)"
            current_emoji = sad_emoji
        elif dominant_emotion == "disgust":
            status = f"DISGUSTED 🤢 ({emotions['disgust']:.1f}%)"
            current_emoji = sad_emoji
        elif dominant_emotion == "neutral":
            status = f"NEUTRAL 😐 ({emotions['neutral']:.1f}%)"
            current_emoji = neutral_emoji
        
        # Display emotion scores on the frame
        y_offset = 100
        cv2.putText(frame, "Emotion Scores:", (10, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 30
        
        for emotion, score in sorted(emotions.items(), key=lambda x: x[1], reverse=True):
            text = f"{emotion}: {score:.1f}%"
            color = (0, 255, 0) if emotion == dominant_emotion else (200, 200, 200)
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 25
    
    # Draw face rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Display main status
    cv2.putText(frame, f"STATUS: {status}", (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Overlay emoji on frame (top right corner)
    if current_emoji is not None and frame_count % 30 == 0:  # Print debug every 30 frames
        print(f"Frame {frame_count}: Attempting to overlay emoji. Status: {status}")
        emoji_x = DISPLAY_WIDTH - EMOJI_WIDTH - 10
        emoji_y = 10
        frame = overlay_emoji_on_frame(frame, current_emoji, (emoji_x, emoji_y))
    elif current_emoji is not None:
        # Overlay without debug
        emoji_x = DISPLAY_WIDTH - EMOJI_WIDTH - 10
        emoji_y = 10
        try:
            frame[emoji_y:emoji_y+EMOJI_HEIGHT, emoji_x:emoji_x+EMOJI_WIDTH] = current_emoji
        except:
            pass
    
    cv2.imshow('Emotion Detection - Press Q to Quit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()
print("Emotion detection stopped.")