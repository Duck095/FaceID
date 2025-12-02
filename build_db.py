# 02_build_db.py
import cv2
import os
import numpy as np
import face_engine as engine
import config

def build():
    print("--- DANG XU LY DU LIEU (INSIGHTFACE) ---")
    print("Vui long cho...")
    
    app = engine.init_app(config.INPUT_SIZE)
    
    embeddings = []
    names = []
    
    if not os.path.exists(config.DATA_DIR):
        print("Chua co du lieu anh!")
        return

    count = 0
    for user in os.listdir(config.DATA_DIR):
        user_path = os.path.join(config.DATA_DIR, user)
        if not os.path.isdir(user_path): continue
        
        print(f"-> Dang hoc khuon mat cua: {user}")
        
        for img_name in os.listdir(user_path):
            img_path = os.path.join(user_path, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
            
            # InsightFace detect & encode
            faces = app.get(img)
            
            if len(faces) > 0:
                # Lấy mặt to nhất
                face = sorted(faces, key=lambda x: x.bbox[2]*x.bbox[3], reverse=True)[0]
                embeddings.append(face.embedding)
                names.append(user)
                count += 1

    if count > 0:
        np.savez(config.DB_PATH, embeddings=embeddings, names=names)
        print(f"\nTHANH CONG! Da luu {count} vector vao database.")
    else:
        print("\nThat bai! Khong tim thay khuon mat nao.")

if __name__ == "__main__":
    build()