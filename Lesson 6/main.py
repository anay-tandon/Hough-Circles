from ast import main

import cv2, numpy as np

# Method 1 = Hough Circle Transform

def detect_circles_hough(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blurred = cv2.medianBlur(gray, 5)

    # detect circles

    circles = cv2.HoughCircles(
        gray_blurred,
        cv2.HOUGH_GRADIENT,
        dp = 1,
        minDist = 20,
        param1 = 50,
        param2 = 30,
        minRadius = 10,
        maxRadius = 80
    )

    count = 0
    if circles is not None:
        circles = np.uint16(np.around(circles))
        count = len(circles[0, :])
        for x, y, r in circles[0, :]:
            cv2.circle(img, (x, y), r, (0, 255, 0), 2) # Circle outline
            cv2.circle(img, (x, y), 2, (0, 0, 255), 3) # Circle center

    print(f"[Hough Circles] Number of circles detected: {count}")
    cv2.imshow("Hough Circles", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return count

# Method 2 - Simple Blob Detection

def detect_circles_blob(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)

    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 100
    params.filterByCircularity = True
    params.minCircularity = 0.8
    params.filterByConvexity = True
    params.minConvexity = 0.8
    params.filterByInertia = True
    params.minInertiaRatio = 0.5

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(image)

    count = len(keypoints)

    # Draw detected blobs
    blobs = cv2.drawKeypoints(image, keypoints, np.array([]), (0, 0, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    text = "Number of circular blobs: " + str(count)
    cv2.putText(blobs, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    print(f"[Blob Detector] Number of circular blobs detected: {count}")
    cv2.imshow("Blob Detection", blobs)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return count

if __name__ == "__main__":
    blob_count = detect_circles_blob("blobs.png")
    hough_count = detect_circles_hough("eyes.jpg")

