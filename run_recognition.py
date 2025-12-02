import cv2
import numpy as np
import time
import multiprocessing as mp
import face_engine as engine
import config
import os
import warnings

# Tắt cảnh báo để log sạch đẹp hơn
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- CẤU HÌNH SỐ LƯỢNG NHÂN CPU ---
NUM_WORKERS = 2 

# =============================================================================
# 1. CLASS FACE TRACKER (GIÚP KHUNG HÌNH BÁM DÍNH, KHÔNG BỊ NHẤP NHÁY)
# =============================================================================
def calculate_iou(boxA, boxB):
    """Tính tỉ lệ chồng lấp giữa 2 khung hình (Intersection over Union)"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

class FaceTracker:
    def __init__(self, max_missing=2):
        # max_missing: Số frame tối đa giữ lại box cũ nếu mất dấu
        # Để thấp (2) để box biến mất nhanh khi quay mặt đi
        self.tracked_objects = [] 
        self.max_missing = max_missing

    def update(self, detections):
        # detections: list [(box, name, score, color), ...]
        if len(detections) == 0:
            for obj in self.tracked_objects:
                obj['missing_count'] += 1
            self.tracked_objects = [x for x in self.tracked_objects if x['missing_count'] <= self.max_missing]
            return self.tracked_objects

        new_tracked = []
        used_det_indices = set()
        
        # 1. Ghép nối khuôn mặt cũ với mới
        for obj in self.tracked_objects:
            obj['missing_count'] += 1
            best_iou = 0
            best_idx = -1
            
            for i, det in enumerate(detections):
                if i in used_det_indices: continue
                iou = calculate_iou(obj['box'], det[0])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i
            
            # Nếu trùng lấp > 30% -> Là cùng 1 người
            if best_iou > 0.3:
                det = detections[best_idx]
                obj['box'] = det[0]
                obj['name'] = det[1]
                obj['score'] = det[2]
                obj['color'] = det[3]
                obj['missing_count'] = 0
                used_det_indices.add(best_idx)
            
            if obj['missing_count'] <= self.max_missing:
                new_tracked.append(obj)

        # 2. Thêm người mới
        for i, det in enumerate(detections):
            if i not in used_det_indices:
                new_obj = {
                    'box': det[0], 'name': det[1], 'score': det[2],
                    'color': det[3], 'missing_count': 0
                }
                new_tracked.append(new_obj)
        
        self.tracked_objects = new_tracked
        return self.tracked_objects

# =============================================================================
# 2. AI WORKER PROCESS (XỬ LÝ ĐA LUỒNG + VECTORIZATION)
# =============================================================================
def ai_worker_process(input_queue, output_queue):
    print(f"-> Worker AI (PID: {os.getpid()}) da khoi dong...")
    
    # Init Model
    app = engine.init_app(config.INPUT_SIZE)
    
    # --- [TỐI ƯU 1] LOAD & VECTORIZE DATABASE 1 LẦN DUY NHẤT ---
    db_final = np.empty((0, 512))
    known_names = np.array([])

    if os.path.exists(config.DB_PATH):
        try:
            data = np.load(config.DB_PATH, allow_pickle=True)
            known_embeds = data['embeddings']
            known_names = data['names']
            # Chuẩn hóa trước toàn bộ DB để dùng phép nhân ma trận
            norms = np.linalg.norm(known_embeds, axis=1, keepdims=True)
            db_final = known_embeds / (norms + 1e-6)
            print(f"   + Worker {os.getpid()}: Da load {len(known_names)} khuon mat.")
        except Exception as e:
            print(f"   ! Loi DB: {e}")

    while True:
        try:
            frame = input_queue.get() 
        except:
            continue
        if frame is None: break

        # --- [TỐI ƯU 2] GIỮ ĐỘ PHÂN GIẢI CAO ĐỂ NHÌN XA HƠN ---
        # Không resize xuống 320x240 nữa, dùng kích thước lớn hơn
        PROCESS_SIZE = (640, 480) 
        img_input = cv2.resize(frame, PROCESS_SIZE)
        
        faces = app.get(img_input)
        results = []
        
        # Tỉ lệ scale (Nếu camera cũng 640x480 thì scale là 1.0)
        orig_h, orig_w = frame.shape[:2]
        scale_x = orig_w / PROCESS_SIZE[0]
        scale_y = orig_h / PROCESS_SIZE[1]
        
        # --- [TỐI ƯU 3] SO KHỚP MA TRẬN (MATRIX MULTIPLICATION) ---
        for face in faces:
            feat = face.embedding
            feat = feat / (np.linalg.norm(feat) + 1e-6) # Chuẩn hóa vector input
            
            name = "Stranger"
            score = 0.0
            color = config.COLOR_RED

            if len(db_final) > 0:
                # Phép nhân ma trận thần thánh: 1 dòng code so sánh với cả nghìn người
                scores = np.dot(db_final, feat)
                best_idx = np.argmax(scores)
                best_score = scores[best_idx]
                
                if best_score > config.SIMILARITY_THRESHOLD:
                    name = known_names[best_idx]
                    score = best_score
                    color = config.COLOR_GREEN
                else:
                    score = best_score

            # Tính box
            box = face.bbox.astype(int)
            real_box = [
                int(box[0] * scale_x), int(box[1] * scale_y),
                int(box[2] * scale_x), int(box[3] * scale_y)
            ]
            results.append((real_box, name, score, color))
            
        if not output_queue.full():
            output_queue.put(results)

# =============================================================================
# 3. MAIN RUN (CAMERA & HIỂN THỊ)
# =============================================================================
def run():
    print(f"--- FACE RECOGNITION PRO (CORES: {NUM_WORKERS}) ---")
    
    # --- [TỐI ƯU 4] ANTI-LAG QUEUE ---
    # Chỉ để maxsize=1 để ép hệ thống luôn xử lý ảnh mới nhất
    input_queue = mp.Queue(maxsize=1)
    output_queue = mp.Queue(maxsize=1)
    
    processes = []
    for i in range(NUM_WORKERS):
        p = mp.Process(target=ai_worker_process, args=(input_queue, output_queue))
        p.daemon = True
        p.start()
        processes.append(p)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Khởi tạo Tracker
    tracker = FaceTracker(max_missing=2) # Chỉ cho phép mất dấu 2 frame
    current_display_faces = [] 
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        # --- [TỐI ƯU 5] CƠ CHẾ DROP FRAME (XẢ HÀNG TỒN) ---
        # Nếu worker đang bận (full queue), vứt ảnh cũ đi để nhường chỗ cho ảnh mới
        if input_queue.full():
            try:
                input_queue.get_nowait()
            except:
                pass
        input_queue.put(frame)

        # Nhận kết quả
        try:
            # get_nowait: Không chờ đợi
            raw_results = output_queue.get_nowait()
            # Có kết quả mới -> Cập nhật Tracker ngay
            current_display_faces = tracker.update(raw_results)
        except:
            pass # Không có kết quả mới -> Giữ nguyên hiển thị cũ

        # Vẽ kết quả từ Tracker
        for obj in current_display_faces:
            box = obj['box']
            name = obj['name']
            score = obj['score']
            color = obj['color']
            
            # Nếu đang mất dấu (missing > 0), vẽ màu vàng cảnh báo
            draw_color = config.COLOR_YELLOW if obj['missing_count'] > 0 else color

            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), draw_color, 2)
            text = f"{name} ({int(score*100)}%)"
            cv2.putText(frame, text, (box[0], box[1]-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, draw_color, 2)

        # FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)}", (520, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        cv2.imshow("Multiprocess FaceID", frame)
        if cv2.waitKey(1) == ord('q'):
            break

    # Cleanup
    for _ in processes:
        input_queue.put(None)
    for p in processes:
        p.join()
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    mp.freeze_support()
    run()