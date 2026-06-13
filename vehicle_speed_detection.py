import cv2
import time
import math

carCascade = cv2.CascadeClassifier('vehicle_classifier.xml')
video = cv2.VideoCapture('traffic_video.mp4')

WIDTH = 1280 
HEIGHT = 720

# Get actual FPS from video
video_fps = video.get(cv2.CAP_PROP_FPS)
if video_fps == 0:
    video_fps = 30  # fallback

print("Video FPS:", video_fps)


def estimateSpeed(location1, location2):
    d_pixels = math.sqrt(
        (location2[0] - location1[0]) ** 2 +
        (location2[1] - location1[1]) ** 2
    )

    ppm = 8.8  # Adjust according to your camera/video
    d_meters = d_pixels / ppm

    speed = d_meters * video_fps * 3.6
    return speed


def trackMultipleObjects():
    rectangleColor = (0, 255, 0)
    frameCounter = 0
    currentCarID = 0

    carTracker = {}
    carLocation1 = {}
    carLocation2 = {}
    speed = {}

    while True:
        start_time = time.time()
        rc, image = video.read()

        if not rc:
            break

        image = cv2.resize(image, (WIDTH, HEIGHT))
        resultImage = image.copy()

        frameCounter += 1
        carIDtoDelete = []

        # Update existing trackers
        for carID in list(carTracker.keys()):
            success, box = carTracker[carID].update(image)

            if not success:
                carIDtoDelete.append(carID)
                continue

            t_x, t_y, t_w, t_h = [int(v) for v in box]
            carLocation2[carID] = [t_x, t_y, t_w, t_h]

        # Remove lost trackers
        for carID in carIDtoDelete:
            carTracker.pop(carID, None)
            carLocation1.pop(carID, None)
            carLocation2.pop(carID, None)
            speed.pop(carID, None)

        # Detect cars every 10 frames
        if frameCounter % 10 == 0:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cars = carCascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=13,
                minSize=(24, 24)
            )

            for (x, y, w, h) in cars:
                matchCarID = None

                for carID in carTracker.keys():
                    t_x, t_y, t_w, t_h = carLocation2.get(carID, (0, 0, 0, 0))

                    if (x <= t_x <= x + w and
                        y <= t_y <= y + h):
                        matchCarID = carID
                        break

                if matchCarID is None:
                    tracker = cv2.TrackerCSRT_create()
                    tracker.init(image, (x, y, w, h))

                    carTracker[currentCarID] = tracker
                    carLocation1[currentCarID] = [x, y, w, h]
                    speed[currentCarID] = None
                    currentCarID += 1

        # Draw rectangles and calculate speed
        for carID in list(carLocation1.keys()):
            if carID in carLocation2:

                x1, y1, w1, h1 = carLocation1[carID]
                x2, y2, w2, h2 = carLocation2[carID]

                carLocation1[carID] = [x2, y2, w2, h2]

                # Speed estimation at specific region
                if speed[carID] is None:
                    if 275 <= y1 <= 285:
                        speed[carID] = estimateSpeed(
                            [x1, y1, w1, h1],
                            [x2, y2, w2, h2]
                        )

                # Draw bounding box
                cv2.rectangle(resultImage,
                              (x2, y2),
                              (x2 + w2, y2 + h2),
                              rectangleColor, 3)

                # Show speed
                if speed[carID] is not None:
                    cv2.putText(resultImage,
                                str(int(speed[carID])) + " km/hr",
                                (int(x2 + w2 / 2), int(y2 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.75,
                                (255, 255, 255), 2)

        cv2.imshow('Vehicle Speed Detection', resultImage)

        if cv2.waitKey(1) == 27:
            break

    video.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    trackMultipleObjects()