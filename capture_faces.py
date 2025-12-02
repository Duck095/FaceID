# 01_capture_data.py
import cv2
import mediapipe as mp
import os
import time
import numpy as np
import config

# --- CẤU HÌNH CHỤP ---
TARGET_PER_POSE = 10  # Số ảnh cần chụp cho mỗi góc
POSES = ["straight", "left", "right", "up", "down"]
POSE_VN = {
    "straight": "NHIN THANG",
    "left": "QUAY TRAI",
    "right": "QUAY PHAI",
    "up": "NGUOC LEN",
    "down": "CUI XUONG"
}

# Khởi tạo MediaPipe (Siêu nhẹ)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_head_pose(lm, w, h):
    """Tính toán hướng mặt từ landmarks"""
    # Hàm lấy tọa độ điểm
    def P(id): return np.array([lm[id].x * w, lm[id].y * h])
    
    nose = P(1)
    left_eye = P(33)
    right_eye = P(263)
    forehead = P(10)
    chin = P(152)

    # Tính tỷ lệ ngang (Yaw)
    d_left = np.linalg.norm(nose - left_eye)
    d_right = np.linalg.norm(nose - right_eye)
    ratio_yaw = d_left / (d_right + 1e-6)

    # Tính tỷ lệ dọc (Pitch)
    d_up = np.linalg.norm(nose - forehead)
    d_down = np.linalg.norm(nose - chin)
    ratio_pitch = d_up / (d_down + 1e-6)

    # Logic xác định hướng (Tinh chỉnh số này nếu cần)
    if ratio_yaw < 0.6: return "right"
    if ratio_yaw > 1.6: return "left"
    if ratio_pitch < 0.5: return "up"
    if ratio_pitch > 1.6: return "down"
    
    return "straight"

def run():
    print("--- FACE CAPTURE (MEDIAPIPE ENGINE) ---")
    name = input("Nhap ten (khong dau, vd: Duc): ").strip()
    if not name: return

    save_path = os.path.join(config.DATA_DIR, name)
    os.makedirs(save_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    counts = {p: 0 for p in POSES}
    
    print("Nhan 'Q' de thoat.")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb_frame)
        
        status = "Khong tim thay mat"
        color = config.COLOR_RED

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            
            # Xác định hướng
            current_pose = get_head_pose(lm, w, h)
            
            # Kiểm tra xem hướng này đã chụp đủ chưa
            if current_pose in POSES:
                if counts[current_pose] < TARGET_PER_POSE:
                    status = f"GIU YEN: {POSE_VN[current_pose]}"
                    color = config.COLOR_GREEN
                    
                    # Tự động lưu ảnh (Auto-capture)
                    # Chỉ lưu nếu ảnh nét (sơ bộ)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
                    
                    if blur > 50: # Ảnh đủ nét
                        filename = f"{name}_{current_pose}_{counts[current_pose]}.jpg"
                        cv2.imwrite(os.path.join(save_path, filename), frame)
                        counts[current_pose] += 1
                    else:
                        status = "Anh mo - Giu yen!"
                        color = config.COLOR_ORANGE
                else:
                    status = "Goc nay da du! Doi goc khac..."
                    color = config.COLOR_YELLOW
            else:
                status = "Huong mat khong xac dinh"
        
        # Kiểm tra hoàn thành
        is_done = all(counts[p] >= TARGET_PER_POSE for p in POSES)
        if is_done:
            status = "HOAN TAT! Nhan Q de ket thuc."
            color = (255, 0, 0)

        # Vẽ UI
        cv2.putText(frame, status, (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Vẽ bảng tiến độ
        y = 30
        for p in POSES:
            c = config.COLOR_GREEN if counts[p] >= TARGET_PER_POSE else (200, 200, 200)
            txt = f"{POSE_VN[p]}: {counts[p]}/{TARGET_PER_POSE}"
            cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
            y += 25

        cv2.imshow("Capture Data", frame)
        if cv2.waitKey(1) == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    
    if is_done:
        print("\n--> Da thu thap xong! Hay chay file 'build_db.py'.")

if __name__ == "__main__":
    run()