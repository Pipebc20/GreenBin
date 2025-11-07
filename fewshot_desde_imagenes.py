import os, cv2, time, numpy as np
import torch
from torchvision import models, transforms
from PIL import Image


# ===== Configuración =====
IMG = 224
TH = 0.45            # umbral de confianza (súbelo si ves confusiones)
CAM_INDEX = 0        # cambia a 1 si usas otra cámara

# Rutas a TUS imágenes de ejemplo (puedes añadir más por clase)
EJEMPLOS = {
    "organico": [
        "ejemplos/organico_tomate.jpg",
    ],
    "aprovechable": [
        "ejemplos/aprovechable_botella.jpg",
    ],
    "no_aprovechable": [
        "ejemplos/no_aprovechable_papel.jpg",
    ]
}

CANECA = {
    "organico": "VERDE (Orgánico)",
    "aprovechable": "BLANCA (Aprovechable/Reciclable)",
    "no_aprovechable": "NEGRA (No aprovechable)"
}

# ===== Modelo base: ResNet18 como extractor de características =====
device = "cpu"
base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
base.fc = torch.nn.Identity()      # quitamos la última capa (quedan embeddings)
base.eval().to(device)

pre = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def cargar_img(path):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"No pude leer: {path}")
    return bgr

def embed_bgr(bgr):
    # bgr viene de OpenCV (BGR). Conviértelo a PIL (RGB) antes del transform.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)                 # <-- clave: usar PIL
    ten = pre(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        v = base(ten).cpu().numpy()[0]
    v = v / (np.linalg.norm(v) + 1e-9)         # normaliza para coseno
    return v

def center_crop(frame, frac=0.6):
    h,w = frame.shape[:2]
    s = int(frac*min(h,w))
    cx, cy = w//2, h//2
    x1, y1 = cx - s//2, cy - s//2
    x2, y2 = x1 + s, y1 + s
    roi = frame[y1:y2, x1:x2]
    return roi, (x1,y1,x2,y2)

def texto(img, t, xy, color, k=0.85, thick=2):
    cv2.putText(img, t, xy, cv2.FONT_HERSHEY_SIMPLEX, k, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, t, xy, cv2.FONT_HERSHEY_SIMPLEX, k, color, thick, cv2.LINE_AA)

# ===== Carga embeddings de tus imágenes y calcula centroides =====
ejemplos = {c: [] for c in EJEMPLOS}
for c, paths in EJEMPLOS.items():
    for p in paths:
        v = embed_bgr(cargar_img(p))
        ejemplos[c].append(v)

centroides = {}
for c, vecs in ejemplos.items():
    M = np.vstack(vecs)
    m = M.mean(axis=0)
    centroides[c] = m / (np.linalg.norm(m) + 1e-9)

def predecir(emb):
    # similitud coseno contra cada centroide
    best_c, best_s = "desconocido", 0.0
    for c, m in centroides.items():
        s = float(np.dot(emb, m))
        if s > best_s:
            best_s, best_c = s, c
    return best_c, best_s

# ===== Demo con webcam =====
cap = cv2.VideoCapture(CAM_INDEX)
assert cap.isOpened(), "No se pudo abrir la cámara"

print("Q/ESC para salir. Coloca el objeto en el marco.")
cons_win = 5            # número de frames para suavizar
hist = []               # historial de predicciones para estabilizar

while True:
    ok, frame = cap.read()
    if not ok: break

    roi, (x1,y1,x2,y2) = center_crop(frame, 0.6)
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,255), 2)

    if roi.size:
        v = embed_bgr(roi)
        cls, conf = predecir(v)
        hist.append((cls, conf))
        if len(hist) > cons_win: hist.pop(0)

        # mayoría simple + promedio de confianzas
        top = max(set([h[0] for h in hist]), key=[h[0] for h in hist].count)
        mean_conf = np.mean([h[1] for h in hist if h[0]==top]) if hist else 0

        color = (0,255,0) if mean_conf >= TH else (0,255,255)
        texto(frame, f"Clase: {top}  Conf: {mean_conf:.2f}", (20,30), color)
        texto(frame, f"Caneca: {CANECA.get(top,'—')}", (20,65),
              (255,255,255) if mean_conf>=TH else (0,255,255))
    else:
        texto(frame, "Mueve el objeto al marco", (20,30), (0,255,255))

    cv2.imshow("GreenBin – 3 objetos (few-shot desde imágenes)", frame)
    k = cv2.waitKey(10) & 0xFF
    if k in (27, ord('q')): break

cap.release(); cv2.destroyAllWindows()
