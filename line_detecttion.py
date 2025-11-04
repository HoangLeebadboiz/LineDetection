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
    if lines is None:
        return []
    # Reduce number of lines if too many are detected
    ys = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        ys.append((y1 + y2) // 2)
    ys_sorted = sorted(ys)
    
    merged = []
    threshold = 5

    for y in ys_sorted:
        if not merged:
            merged.append([y])
        else:
            # nếu y gần nhóm trước đó → thêm vào nhóm
            if abs(y - np.mean(merged[-1])) < threshold:
                merged[-1].append(y)
            else:
                merged.append([y])
    final_ys = [np.mean(g) for g in merged]
        
    return final_ys

def draw_to_orin(raw_img: np.ndarray, lines: list, offset: tuple, limit: tuple, color: tuple) -> np.ndarray:
    img_with_lines = raw_img.copy()
    for y in lines:
        y_int = int(y) + offset[1]
        cv2.line(img_with_lines, (0 + offset[0], y_int), (limit[0] + offset[0], y_int), color, 2)
    return img_with_lines



if __name__ == "__main__":
    img_path = "D:\\HoangLee\\Practice\\LineDetection\\data\\20231120_164556616.png"
    img = cv2.imread(img_path)
    img_roi_top_left = (10, 105)
    img_roi_bottom_right = (530, 580)
    top_left = (10, 160)
    bottom_right = (460, 515)
    cropped_img = img[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]
    roi = cropped_img.copy()
    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([90, 255, 255])
    mask = cv2.inRange(roi_hsv, lower_green, upper_green)
    print(f"Mask shape: {mask.shape}")
    
    lines = line_detection(mask)
    print(f"Detected lines: {lines}")
    
    thresh_roi = cv2.threshold(roi_gray, 50, 255, cv2.THRESH_BINARY)[1]
    opened_roi = cv2.morphologyEx(thresh_roi, cv2.MORPH_OPEN, np.ones((10,10), np.uint8))
    
    true_lines = line_detection(opened_roi)

    image_with_lines = draw_to_orin(img, lines, (img_roi_top_left[0], top_left[1]), (bottom_right[0], bottom_right[1]), (0, 0, 255))
    image_with_lines = draw_to_orin(image_with_lines, true_lines, (img_roi_top_left[0], top_left[1]), (bottom_right[0], bottom_right[1]), (255, 0, 0))
    image_with_lines = cv2.cvtColor(image_with_lines, cv2.COLOR_BGR2RGB)
    plt.imshow(image_with_lines)
    plt.show()