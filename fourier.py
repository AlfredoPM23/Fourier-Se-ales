import numpy as np
import matplotlib.pyplot as plt

# =========================================
# 1. Definición de la señal en el tiempo
# =========================================

fs = 1000                 # Frecuencia de muestreo
t = np.linspace(-1, 1, fs)

seno = np.sin(2 * np.pi * 5 * t)        # Señal senoidal 5 Hz
escalon = np.heaviside(t, 1)            # Función escalón
pulso = np.where(np.abs(t) < 0.2, 1, 0) # Pulso rectangular

# =========================================
# 2. Transformada de Fourier
# =========================================

SENO_FFT = np.fft.fft(seno)
ESCALON_FFT = np.fft.fft(escalon)
PULSO_FFT = np.fft.fft(pulso)

freq = np.fft.fftfreq(len(t), d=1/fs)

# =========================================
# 3. Visualización
# =========================================

plt.figure(figsize=(12, 8))

plt.subplot(3, 2, 1)
plt.plot(t, seno)
plt.title("Señal Senoidal (Tiempo)")

plt.subplot(3, 2, 2)
plt.plot(freq, np.abs(SENO_FFT))
plt.title("FFT Señal Senoidal")

plt.subplot(3, 2, 3)
plt.plot(t, escalon)
plt.title("Función Escalón (Tiempo)")

plt.subplot(3, 2, 4)
plt.plot(freq, np.abs(ESCALON_FFT))
plt.title("FFT Función Escalón")

plt.subplot(3, 2, 5)
plt.plot(t, pulso)
plt.title("Pulso Rectangular (Tiempo)")

plt.subplot(3, 2, 6)
plt.plot(freq, np.abs(PULSO_FFT))
plt.title("FFT Pulso Rectangular")

plt.tight_layout()
plt.show()
