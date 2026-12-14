import mediapipe as mp, numpy as np, sys
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
opts=vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=sys.argv[1]),num_faces=1)
det=vision.FaceLandmarker.create_from_options(opts)
img=mp.Image.create_from_file(sys.argv[2])
r=det.detect(img)
lm=np.array([[p.x,p.y,p.z] for p in r.face_landmarks[0]])
print(lm.shape, lm.min(0), lm.max(0))
np.save(sys.argv[3],lm)
