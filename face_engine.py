from insightface.app import FaceAnalysis

def init_app(input_size):
    # ctx_id=0 (GPU) hoặc -1 (CPU). Để -1 cho an toàn.
    app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=-1, det_size=input_size)
    return app