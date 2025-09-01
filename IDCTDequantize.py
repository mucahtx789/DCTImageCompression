import numpy as np
import cv2
from PIL import Image
from scipy.fftpack import dct, idct
import matplotlib.pyplot as plt

# --- 1. Sıkıştırılmış görseli oku ---
image_path = "compressed_picture.jpg"  # JPEG kalite 10 ile sıkıştırılmış resmi kullan
compressed_bgr = cv2.imread(image_path)
if compressed_bgr is None:
    raise FileNotFoundError(f"'{image_path}' bulunamadı. Dosya yolunu kontrol et.")

# OpenCV BGR -> RGB
compressed = cv2.cvtColor(compressed_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

# --- 2. Görüntüyü 8'in katına indir ---
h, w, c = compressed.shape
h = (h // 8) * 8
w = (w // 8) * 8
compressed = compressed[:h, :w, :]

# --- 3. Quantization matrisi (JPEG standardı) ---
Q = np.array([
 [16,11,10,16,24,40,51,61],
 [12,12,14,19,26,58,60,55],
 [14,13,16,24,40,57,69,56],
 [14,17,22,29,51,87,80,62],
 [18,22,37,56,68,109,103,77],
 [24,35,55,64,81,104,113,92],
 [49,64,78,87,103,121,120,101],
 [72,92,95,98,112,100,103,99]])

# --- 4. Boş matris (ters işlem sonucu için) ---
reconstructed = np.zeros_like(compressed)

# --- 5. Kanal kanal IDCT, Dequantize, Quantize, DCT uygula ---
for ch in range(3):
    channel = compressed[:,:,ch]
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = channel[i:i+8, j:j+8]

            # IDCT uygula (2D)
            idct_block = idct(idct(block.T, norm='ortho').T, norm='ortho')

            # Dequantize (tahmini geri dönüş)
            dequant_block = idct_block * Q

            # Quantize (orijinale yakın simülasyon)
            quant_block = np.round(dequant_block / Q)

            # DCT uygula (2D)
            dct_block = dct(dct(quant_block.T, norm='ortho').T, norm='ortho')

            # Sonucu kaydet (piksel aralığı 0-255 arasında olmalı)
            reconstructed[i:i+8, j:j+8, ch] = np.clip(dct_block, 0, 255)

# --- 6. Görselleri göster ---
plt.figure(figsize=(15,5))
plt.subplot(1,2,1)
plt.imshow(compressed.astype(np.uint8))
plt.title("Sıkıştırılmış JPEG")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(reconstructed.astype(np.uint8))
plt.title("Ters DCT Simülasyonu")
plt.axis('off')
plt.show()

# --- 7. Dosya olarak kaydet ---
Image.fromarray(reconstructed.astype(np.uint8)).save("reconstructed_color.jpg")

print("Ters DCT simülasyonu sonucu kaydedildi.")
