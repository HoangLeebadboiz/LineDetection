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

if __name__ == "__main__":
    img_path = "D:\\HoangLee\\Practice\\LineDetection\\data\\20231120_164556616.png"
    img = cv2.imread(img_path)
    img_roi_top_left = (10, 105)
    img_roi_bottom_right = (530, 580)
    top_left = (10, 160)
    bottom_right = (460, 515)
    cropped_img = img[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]
    roi = cropped_img.copy()
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([90, 255, 255])
    mask = cv2.inRange(roi, lower_green, upper_green)
    print(f"Mask shape: {mask.shape}")
    mask_roi = mask[55:410, 0:450]
    
    lines = line_detection(mask_roi)
    print(f"Detected lines: {lines}")

    # Vẽ line lên ảnh màu
    img_color = cv2.cvtColor(mask_roi, cv2.COLOR_GRAY2BGR)
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Lọc các line gần nằm ngang
            if abs(angle) < 10:
                cv2.line(img_color, (x1, y1), (x2, y2), (0, 255, 0), 2)
    plt.imshow(cropped_img, cmap='gray')
    plt.show()