"""
Implementación y análisis de un sistema de Modulación en Amplitud (AM)
Autor: [Tu Nombre]
Descripción: Simulación de una señal AM en dominio del tiempo y frecuencia,
evaluando ruido (AWGN), atenuación y distorsión por sobremodulación.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# ==============================================================================
# 1. DEFINICIÓN DE LA SEÑAL DE ENTRADA (MENSAJE) Y PORTADORA
# ==============================================================================
fs = 10000          # Frecuencia de muestreo (Hz) - cumple Nyquist (fs >> 2*fc)
duracion = 0.05     # Duración de la simulación en segundos
t = np.linspace(0, duracion, int(fs * duracion), endpoint=False)

# Parámetros del mensaje (baja frecuencia)
fm = 50             # Frecuencia del mensaje (Hz)
Am = 1.0            # Amplitud del mensaje
mensaje = Am * np.cos(2 * np.pi * fm * t)

# Parámetros de la portadora (alta frecuencia)
fc = 1000           # Frecuencia de la portadora (Hz)
Ac = 1.0            # Amplitud de la portadora
portadora = Ac * np.cos(2 * np.pi * fc * t)

# Graficar señal de entrada antes de la modulación
plt.figure(figsize=(10, 4))
plt.plot(t, mensaje, color='tab:blue', linewidth=1.5)
plt.title('Señal de entrada (Mensaje en banda base)')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('1_senal_mensaje.png', dpi=150)
plt.show()

# ==============================================================================
# 2. IMPLEMENTACIÓN DE LA MODULACIÓN EN AMPLITUD (AM)
# ==============================================================================
# Índice de modulación normal (0 < mu <= 1 evita distorsión de envolvente)
mu_normal = 0.8
senal_am = Ac * (1 + mu_normal * (mensaje / Am)) * np.cos(2 * np.pi * fc * t)

# Función auxiliar para calcular el espectro de frecuencia (FFT de un solo lado)
def calcular_espectro(senal, fs):
    N = len(senal)
    yf = fft(senal)
    xf = fftfreq(N, 1 / fs)
    # Tomar solo frecuencias positivas
    idx = xf >= 0
    return xf[idx], (2.0 / N) * np.abs(yf[idx])

# ==============================================================================
# 3. VISUALIZACIÓN DE LA SEÑAL MODULADA (TIEMPO Y FRECUENCIA)
# ==============================================================================
frecuencias, espectro_am = calcular_espectro(senal_am, fs)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

# Dominio del tiempo
ax1.plot(t, senal_am, color='tab:orange', label=f'Señal AM (μ = {mu_normal})')
ax1.plot(t, Ac * (1 + mu_normal * (mensaje / Am)), 'k--', alpha=0.6, label='Envolvente superior')
ax1.set_title('Señal Modulada en Amplitud - Dominio del Tiempo')
ax1.set_xlabel('Tiempo (s)')
ax1.set_ylabel('Amplitud')
ax1.legend(loc='upper right')
ax1.grid(True, linestyle='--', alpha=0.6)

# Dominio de la frecuencia
ax2.stem(frecuencias, espectro_am, basefmt=" ")
ax2.set_xlim(fc - 250, fc + 250)  # Zoom alrededor de la portadora y bandas laterales
ax2.set_title('Espectro de Frecuencia de la Señal AM (Portadora y Bandas Laterales)')
ax2.set_xlabel('Frecuencia (Hz)')
ax2.set_ylabel('Magnitud')
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('2_am_tiempo_frecuencia.png', dpi=150)
plt.show()

# ==============================================================================
# 4. ANÁLISIS DE RUIDO, ATENUACIÓN Y DISTORSIÓN
# ==============================================================================
np.random.seed(42)  # Semilla para reproducibilidad

# Escenario A: Ruido Blanco Gaussiano Aditivo (AWGN)
ruido = np.random.normal(0, 0.35, size=senal_am.shape)
senal_con_ruido = senal_am + ruido

# Escenario B: Atenuación del canal (pérdida del 60% de amplitud)
factor_atenuacion = 0.4
senal_atenuada = senal_am * factor_atenuacion

# Escenario C: Distorsión por sobremodulación (mu > 1)
mu_sobre = 1.5
senal_sobremodulada = Ac * (1 + mu_sobre * (mensaje / Am)) * np.cos(2 * np.pi * fc * t)

# Graficar comparación de escenarios en el dominio del tiempo
fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

axs[0].plot(t, senal_con_ruido, color='tab:red', linewidth=0.9)
axs[0].set_title('Escenario A: Señal AM con Ruido (AWGN, σ = 0.35)')
axs[0].set_ylabel('Amplitud')
axs[0].grid(True, linestyle='--', alpha=0.6)

axs[1].plot(t, senal_atenuada, color='tab:green', linewidth=1.0)
axs[1].set_title(f'Escenario B: Señal AM Atenuada (Factor = {factor_atenuacion})')
axs[1].set_ylabel('Amplitud')
axs[1].set_ylim(-2.0, 2.0)  # Misma escala para evidenciar la pérdida de amplitud
axs[1].grid(True, linestyle='--', alpha=0.6)

axs[2].plot(t, senal_sobremodulada, color='tab:purple', linewidth=1.0)
axs[2].set_title(f'Escenario C: Distorsión por Sobremodulación (μ = {mu_sobre} > 1)')
axs[2].set_xlabel('Tiempo (s)')
axs[2].set_ylabel('Amplitud')
axs[2].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('3_escenarios_canal.png', dpi=150)
plt.show()

# Comparación espectral: Señal ideal vs Señal con ruido
_, espectro_ruido = calcular_espectro(senal_con_ruido, fs)

plt.figure(figsize=(10, 4))
plt.plot(frecuencias, espectro_ruido, color='tab:red', alpha=0.7, label='Con Ruido AWGN')
plt.plot(frecuencias, espectro_am, color='tab:blue', linewidth=1.5, label='AM Ideal')
plt.xlim(fc - 300, fc + 300)
plt.title('Impacto del Ruido en el Dominio de la Frecuencia')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('4_espectro_ruido.png', dpi=150)
plt.show()