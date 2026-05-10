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

hough_count = detect_circles_hough("eyes.jpg")

# Method 2 - Simple Blob Detection

#def detect_circles_blob(image_path):