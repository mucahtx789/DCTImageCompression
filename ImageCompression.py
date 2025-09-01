import numpy as np
import cv2
from PIL import Image
from scipy.fftpack import dct, idct
import matplotlib.pyplot as plt
import io


# --- 1. Görseli dosyadan oku ---
# Resmin dosya yolunu kendi bilgisayarına göre değiştir
image_path = "resim.jpeg"
original_bgr = cv2.imread(image_path)
if original_bgr is None:
    raise FileNotFoundError(f"'{image_path}' bulunamadı. Dosya yolunu kontrol et.")
    
# OpenCV BGR formatında okur, RGB’ye çevir
original = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

# --- 2. Görüntüyü 8’in katına indir ---
h, w, c = original.shape
h = (h // 8) * 8
w = (w // 8) * 8
original = original[:h, :w, :]

# --- 3. JPEG kalite 10 ile sıkıştırılmış resmi oluştur ---
pil_img = Image.fromarray(original.astype(np.uint8))
buffer = io.BytesIO()
pil_img.save(buffer, format="JPEG", quality=10)
buffer.seek(0)
compressed_pil = Image.open(buffer)
compressed = np.array(compressed_pil).astype(np.float32)

# --- 4. Quantization matrisi ---
Q = np.array([
 [16,11,10,16,24,40,51,61],
 [12,12,14,19,26,58,60,55],
 [14,13,16,24,40,57,69,56],
 [14,17,22,29,51,87,80,62],
 [18,22,37,56,68,109,103,77],
 [24,35,55,64,81,104,113,92],
 [49,64,78,87,103,121,120,101],
 [72,92,95,98,112,100,103,99]])

# --- 5. Boş matris (IDCT sonucu için) ---
idct_img = np.zeros_like(original)

# --- 6. Kanal kanal DCT, Quantize, IDCT uygula ---
for ch in range(3):
    channel = original[:,:,ch]
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = channel[i:i+8, j:j+8]

            # DCT uygula (2D)
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')

            # Quantize
            quant_block = np.round(dct_block / Q)

            # Dequantize
            dequant_block = quant_block * Q

            # IDCT uygula (2D)
            idct_block = idct(idct(dequant_block.T, norm='ortho').T, norm='ortho')

            # Sonucu kaydet (piksel aralığı 0-255 arasında olmalı)
            idct_img[i:i+8, j:j+8, ch] = np.clip(idct_block, 0, 255)

# --- 7. Görselleri göster (isteğe bağlı) ---
plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(original.astype(np.uint8))
plt.title("Orijinal (Renkli)")
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(compressed.astype(np.uint8))
plt.title("JPEG Sıkıştırılmış (Kalite 10)")
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(idct_img.astype(np.uint8))
plt.title("DCT+Quantize+IDCT Sonucu")
plt.axis('off')
plt.show()

# --- 8. Resimleri dosya olarak kaydet ---
Image.fromarray(original.astype(np.uint8)).save("original_color.jpg")
Image.fromarray(compressed.astype(np.uint8)).save("compressed_color.jpg")
Image.fromarray(idct_img.astype(np.uint8)).save("idct_result_color.jpg")

print("Orijinal, sıkıştırılmış ve IDCT sonucu görseller kaydedildi.")
