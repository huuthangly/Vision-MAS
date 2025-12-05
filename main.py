from gemini.gemini_realtime import GeminiRealtime
from YOLO.yolo_detector import YOLODetector
from ultralytics import YOLO
import asyncio 
import cv2
import logging
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

async def main():
    video_source = "Car-driving.mp4"
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        logger.error(f"Failed to open video source: {video_source}")
        raise SystemExit(1)

    gemini = GeminiRealtime()
    await gemini.connect()
    detector = YOLODetector(gemini.session)
    response_task = asyncio.create_task(gemini.listen_responses())

    print("\nType your questions (press Enter to send, 'q' to quit):\n")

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
                        gemini.send_input(text=user_input),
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
        result = model(video_source, save=False, show=True, verbose=False, conf=0.5)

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
        # Close Gemini session
        await gemini.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    asyncio.run(main())