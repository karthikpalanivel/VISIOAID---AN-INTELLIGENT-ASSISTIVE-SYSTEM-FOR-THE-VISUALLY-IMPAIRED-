import cv2
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import pyttsx3

# Load BLIP model
print("⏳ Loading image captioning model...")
processor = BlipProcessor.from_pretrained("./blip_model")
model = BlipForConditionalGeneration.from_pretrained("./blip_model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print("✅ Model loaded on", device)

# Function to generate caption
def generate_caption(image_pil):
    inputs = processor(images=image_pil, return_tensors="pt").to(device)
    output = model.generate(**inputs)
    caption = processor.decode(output[0], skip_special_tokens=True)
    print(f"📸 Caption: {caption}")
    return caption

# Function to speak caption - reinitialize engine every time (FIX)
def speak_caption(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.say(text)
        engine.runAndWait()
        engine.stop()  # Force release resources
    except Exception as e:
        print("❌ Error speaking:", e)

# Main loop
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam.")
        return

    print("📷 Press SPACE to capture | ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame.")
            break

        cv2.imshow("BlindVisionHelper - Press SPACE", frame)

        key = cv2.waitKey(1)
        if key == 27:  # ESC
            print("👋 Exiting.")
            break
        elif key == 32:  # SPACE
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            caption = generate_caption(pil_image)
            speak_caption(caption)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
