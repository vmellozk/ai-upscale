import os
import cv2
import urllib.request
from basicsr.archs.srvgg_arch import SRVGGNetCompact
from realesrgan import RealESRGANer

# CONFIG
INPUT_DIR = "input_images"
OUTPUT_DIR = "output_images"
MODEL_PATH = "realesr-general-x4v3.pth"
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 🔽 Baixar modelo automaticamente
if not os.path.exists(MODEL_PATH):
    print("📥 Baixando modelo Real-ESRGAN...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("✅ Modelo baixado!")
    
# Modelo
model = SRVGGNetCompact(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_conv=32,
    upscale=4,
    act_type='prelu'
)

# ⚙️ Inicialização
upsampler = RealESRGANer(
    scale=4,
    model_path=MODEL_PATH,
    model=model,   # 🔥 agora SIM
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=False
)

def upscale_image(input_path, output_path):
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    output, _ = upsampler.enhance(img, outscale=4)
    cv2.imwrite(output_path, output)

# 🔁 Loop nas imagens
for filename in os.listdir(INPUT_DIR):
    if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, f"upscaled_{filename}")

        print(f"🖼️ Processando: {filename}")
        upscale_image(input_path, output_path)

print("🚀 Upscale finalizado!")
