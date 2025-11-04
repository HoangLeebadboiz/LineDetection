import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_roi(image: np.ndarray, top_left: tuple, bottom_right: tuple) -> np.ndarray:
    return image[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]

def line_detection(mask: np.ndarray):
    edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=80,
        maxLineGap=40
    )
    return lines

if __name__ == "__main__":
    img_path = "D:\\HoangLee\\Practice\\LineDetection\\data\\20231120_164558141.png"
    img = cv2.imread(img_path)
    top_left = (10, 105)
    bottom_right = (530, 580)
    cropped_img = img[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]
    roi = cropped_img.copy()
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([90, 255, 255])
    mask = cv2.inRange(roi, lower_green, upper_green)
    print(f"Mask shape: {mask.shape}")
    mask_roi = mask[55:410, 0:450]
    
    lines = line_detection(mask_roi)

    # Vẽ line lên ảnh màu
    img_color = cv2.cvtColor(mask_roi, cv2.COLOR_GRAY2BGR)
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Lọc các line gần nằm ngang
            if abs(angle) < 10:
                cv2.line(img_color, (x1, y1), (x2, y2), (0, 255, 0), 2)
    plt.imshow(img_color, cmap='gray')
    plt.show()