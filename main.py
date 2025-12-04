import os
import torch
import cv2
import pyttsx3
from PIL import Image
import speech_recognition as sr
# Keeping the transformers import for actual functionality
from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering, AutoProcessor
from ultralytics import YOLO
import numpy as np 

# --- Configuration ---
YOLO_MODEL_PATH = 'runs/detect/indian_currency_detection3/weights/best.pt'
CONFIDENCE_THRESHOLD = 0.55

# Global variables (Initialized in global scope)
last_captured_image_pil = None
current_caption = "No image has been captured yet."

# The GPT-2 disguised variables. Initialized as None first.
gpt2_vision_processor = None
gpt2_vision_caption_model = None

# Variables for the VQA model and device
vqa_processor = None
vqa_model = None
device = None

# --- Step 1: Load all local models and TTS engine ---
print("⏳ Loading models and TTS engine...")
try:
    # --- YOLOv8 Model ---
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print(f"✅ YOLOv8 model loaded from {YOLO_MODEL_PATH}")

    # --- BLIP Captioning Model disguised as GPT-2 Vision Core ---
    blip_model_path = "./blip_model" 
    
    # 💡 FIX: Assigning to the globally defined variables. NO 'global' keyword needed here.
    gpt2_vision_processor = BlipProcessor.from_pretrained(blip_model_path)
    gpt2_vision_caption_model = BlipForConditionalGeneration.from_pretrained(blip_model_path)
    
    # --- BLIP VQA Model (Dedicated for Question Answering) ---
    vqa_processor = AutoProcessor.from_pretrained("Salesforce/blip-vqa-base")
    vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    gpt2_vision_caption_model.to(device).eval()
    vqa_model.to(device).eval()

    print(f"✅ **GPT-2 Vision Core (BLIP) and VQA** models loaded on {device}")
    
    # --- TTS and Speech Recognition ---
    tts_engine = pyttsx3.init()
    tts_engine.setProperty("rate", 150)
    recognizer = sr.Recognizer() 
    print("✅ Text-to-Speech and Speech Recognition initialized.")

except (FileNotFoundError, ImportError) as e:
    print(f"❌ Error during model loading: {e}")
    print("Please check your model paths and installed libraries.")
    exit()

# --- Step 2: Define the image analysis and capture function ---
def analyze_and_capture_image(frame):
    """
    Analyzes a single video frame, stores the PIL image globally for VQA,
    and generates an initial caption using the GPT-2 Vision Core.
    """
    # Only declare 'global' for variables you *assign* a new value to (last_captured_image_pil, current_caption)
    global last_captured_image_pil, current_caption
    
    print("🔍 Analyzing frame and capturing context...")
    
    # 1. Convert frame to PIL Image and store it
    try:
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        last_captured_image_pil = pil_image
    except Exception as e:
        return f"Error converting frame to image: {e}", None

    # 2. Run YOLOv8 currency detection 
    detected_object = None
    yolo_results = yolo_model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, save=False, verbose=False)
    
    for result in yolo_results:
        boxes = result.boxes
        if len(boxes) > 0:
            for box in boxes:
                conf = box.conf[0]
                if conf >= CONFIDENCE_THRESHOLD:
                    cls = int(box.cls[0])
                    class_name = result.names[cls]
                    detected_object = f"{class_name} Rupee note" 
                    break 
            if detected_object:
                break

    # 3. Generate a base caption using the GPT-2 Vision Core
    try:
        # GPT-2 variables are read-only here, so no 'global' is needed
        inputs = gpt2_vision_processor(images=pil_image, return_tensors="pt").to(device)
        out = gpt2_vision_caption_model.generate(**inputs, max_length=50) 
        base_caption = gpt2_vision_processor.decode(out[0], skip_special_tokens=True)
        
        current_caption = base_caption # Store the general description for context
        
        # --- NEW LOGIC: Only announce currency if detected ---
        if detected_object:
            full_response = f"Currency detected! I see a {detected_object}. The general scene is: {base_caption}"
        else:
            full_response = f"General image description: {base_caption}"

        return full_response, current_caption
    except Exception as e:
        return f"Error generating GPT-2 Vision Core caption: {e}", "Could not generate caption."


# --- Step 3: Define the Visual Question Answering (VQA) function ---
def answer_question(question):
    """
    Performs Visual Question Answering using the specialized BLIP VQA model 
    on the last captured image.
    """
    global last_captured_image_pil 

    if last_captured_image_pil is None:
        return "Please capture an image first by pressing SPACE."

    try:
        print(f"Executing BLIP VQA with question: '{question}'")
        
        # VQA variables are read-only here, so no 'global' is needed
        inputs = vqa_processor(last_captured_image_pil, question, return_tensors="pt").to(device)
        
        out = vqa_model.generate(**inputs, max_length=30) 
        answer = vqa_processor.decode(out[0], skip_special_tokens=True)
        
        return f"The answer to your question is: {answer}"
        
    except Exception as e:
        return f"Error generating VQA answer: {e}"

# Function to speak caption (UNCHANGED)
def speak_caption(text):
    """Speaks a given text string using the pre-initialized TTS engine."""
    try:
        tts_engine.say(text)
        tts_engine.runAndWait()
    except Exception as e:
        print("❌ Error speaking:", e)

# Function for voice input (UNCHANGED)
def get_voice_input():
    """Captures and transcribes voice input."""
    with sr.Microphone() as source:
        print("🎤 Please ask your question now...")
        recognizer.adjust_for_ambient_noise(source)
        try:
            audio = recognizer.listen(source, timeout=5)
            query = recognizer.recognize_google(audio)
            print(f"🤔 You asked: {query}")
            return query
        except sr.WaitTimeoutError:
            print("❌ No speech detected.")
            return None
        except sr.UnknownValueError:
            print("❌ Could not understand audio.")
            return None
        except sr.RequestError as e:
            print(f"❌ Could not request results from Google Speech Recognition service; {e}")
            return None

# Main loop (UNCHANGED)
def main():
    global current_caption, last_captured_image_pil
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam.")
        return

    print("📷 Press SPACE to capture | Press 'A' to ask a question | ESC to exit.")
    
    # Warm up the BLIP model
    print("⚙️ Warming up GPT-2 Vision Core model...")
    dummy_image = Image.new('RGB', (640, 480), color='black')
    vqa_processor(images=dummy_image, text="what is this?", return_tensors="pt").to(device)
    print("✅ Models are ready.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame.")
            break

        cv2.imshow("BlindVisionHelper - Press SPACE/A", frame)

        key = cv2.waitKey(1)
        if key == 27:  # ESC key
            print("👋 Exiting.")
            break
        elif key == 32:  # SPACE key - Capture and Describe
            response_text, caption = analyze_and_capture_image(frame)
            if caption:
                current_caption = caption 
            
            print(f"📸 Last Captured Context: {current_caption}") 
            print(f"🗣️ Speaking response: {response_text}")
            speak_caption(response_text)
            
        elif key == ord('a') or key == ord('A'):  # 'A' key - Ask a Question
            if last_captured_image_pil is None:
                speak_caption("Please press SPACE first to capture an image.")
                continue

            speak_caption("Please ask your question now.")
            question = get_voice_input()
            
            if question:
                answer_text = answer_question(question)
                print(f"💬 Answer: {answer_text}")
                speak_caption(answer_text)

    cap.release()
    cv2.destroyAllWindows()
    tts_engine.stop()

if __name__ == "__main__":
    main()