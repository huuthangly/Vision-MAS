from ultralytics import YOLO
import numpy as np
from pathlib import Path
import logging
import cv2
from google.genai.live import AsyncSession
from google.genai.types import Blob
from PIL import Image
import io
import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor

# Add parent directory to path to import Gemini_test
sys.path.append(str(Path(__file__).parent.parent))
from gemini.gemini_realtime import get_session_context

logger = logging.getLogger(__name__)

class YOLODetector:  
    def __init__(
        self,
        session: AsyncSession,
        model_path: str = "YOLO_models/yolo11n.pt",
        conf_threshold: float = 0.5,
        img_size: int = 416,
        device: str = "cpu",
        max_workers: int = 24,
    ):
        self.session = session
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.img_size = img_size
        self.device = device
        self.max_workers = max_workers

        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
    
        self.load_model()

    def load_model(self):
        if not Path(self.model_path).exists():
            logger.warning(f"Model file not found at {self.model_path}. YOLO will download it from the internet.")
        self.model = YOLO(self.model_path)
        self.model.to(self.device)

    async def detect_objects(self, frame: np.ndarray):
        loop = asyncio.get_running_loop()
        
        #Run the processing in a thread pool
        image_bytes, annotated_frame = await loop.run_in_executor(
            self.executor,
            self._process_sync,
            frame
        )

        blob = Blob(data=image_bytes, mime_type="image/png")
        await self.session.send_realtime_input(media=blob)

        cv2.imshow("YOLO detections", annotated_frame)

        return annotated_frame

    def _process_sync(self, frame: np.ndarray):
        results = self.model.predict(frame, conf=self.conf_threshold, imgsz=self.img_size, device=self.device, max_det=self.max_workers, show=False, verbose=False)

        annotated_frame = frame.copy()
        boxes = results[0].boxes
        names = results[0].names 

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])  
            label = f"{names[cls]} {conf:.2f}"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Use PNG encoding
        _, buffer = cv2.imencode('.png', annotated_frame)
        image_bytes = buffer.tobytes()

        return image_bytes, annotated_frame

async def main():
    video_source = "Car-driving.mp4"
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        logger.error(f"Failed to open video source: {video_source}")
        raise SystemExit(1)

    # Create session context and enter it
    async with get_session_context() as session:
        detector = YOLODetector(session)
        
        # Start response listener in background (non-blocking)
        async def listen_responses():
            try:
                while True:
                    try:
                        async for server_message in session.receive():
                            # Check if this is a model response
                            is_response = (
                                server_message
                                and server_message.server_content
                                and server_message.server_content.model_turn
                            )
                            
                            if is_response:
                                # Get the parts from the model turn
                                parts = server_message.server_content.model_turn.parts
                                
                                if parts:
                                    for part in parts:
                                        # Check if part has text
                                        if hasattr(part, 'text') and part.text:
                                            # Check if it's a thought (internal reasoning) or actual output
                                            if hasattr(part, 'thought') and part.thought:
                                                print(f"💭 Gemini thinking: {part.text}")
                                            else:
                                                print(f"\n🤖 Gemini: {part.text}\n")
                                        
                                        # Handle inline data (images, audio, etc.)
                                        elif hasattr(part, 'inline_data') and part.inline_data:
                                            print("📷 Received media data from Gemini")
                            
                            # Handle turn complete
                            is_turn_complete = (
                                server_message
                                and server_message.server_content
                                and server_message.server_content.turn_complete
                            )
                            if is_turn_complete:
                                print("Turn complete - ready for next message")
                        
                    except StopAsyncIteration:
                        print("Receive stream ended, restarting...")
                        await asyncio.sleep(0.1)
                        
            except asyncio.CancelledError:
                print("Response listener cancelled")
                raise
            except Exception as e:
                print(f"Error in response listener: {e}")
                import traceback
                traceback.print_exc()
        
        # Start listening for responses in the background
        response_task = asyncio.create_task(listen_responses())

        print("\n💬 Type your questions (press Enter to send, 'q' to quit):\n")
        
        # Get the event loop for this async context
        loop = asyncio.get_event_loop()
        
        # Simple function to read input and send directly
        def read_and_send():
            while True:
                try:
                    user_input = input("You: ")
                    if user_input.strip().lower() == 'q':
                        break
                    if user_input.strip():
                        print(f"📤 Sending: {user_input}\n")
                        # Send directly to session using the main event loop
                        asyncio.run_coroutine_threadsafe(
                            session.send_realtime_input(text=user_input),
                            loop
                        )
                        print("Message sent successfully") 
                except (EOFError, KeyboardInterrupt):
                    break
        
        # Use ThreadPoolExecutor for input reading (consistent with rest of code)
        input_executor = ThreadPoolExecutor(max_workers=1)
        input_future = input_executor.submit(read_and_send)

        def play_video():
            model = YOLO("YOLO_models/yolov10n.pt")
            result = model(video_source, save=False, show=True, verbose=False)

        # Play_executor = ThreadPoolExecutor(max_workers=24)
        # Play_future = Play_executor.submit(play_video)
        
        frame_count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % 30 == 0:
                    await detector.detect_objects(frame)
                    
                frame_count += 1

                #Control the frame rate to 30fps
                await asyncio.sleep(0.033)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            # Cancel response listener
            response_task.cancel()
            try:
                await response_task
            except asyncio.CancelledError:
                pass
            # Shutdown input executor
            input_executor.shutdown(wait=False)
            cap.release()
            cv2.destroyAllWindows()
    
    
    

if __name__ == "__main__":
    asyncio.run(main())

    
    

