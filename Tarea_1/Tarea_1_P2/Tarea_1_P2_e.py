import numpy as np
import time

#definir la señal
def señal_discreta(f1, f2, t_inicial, t_final, N):
    #definir el tiempo
    tn = np.linspace(t_inicial, t_final, N)
    #definir xn
    xn = np.sin(2*np.pi*f1*tn) + 0.5*np.sin(2 * np.pi*f2*tn)
    return xn

#########################################################################

#Calcular la Tranformada de Fourier Discreta por medio de la implementación directa
def dft_definicion(xn):

#Definir la variable vacia que entrega la transformada
    N = len(xn)
    Xk = np.zeros(N, dtype=complex)

 # for relacionado con el k de la transformada

    for k in range(N):
        sumatoria = 0.0
        # for relacionado con la sumatoria
        for n in range(N):
            exponencial = np.exp((-1j * 2 * np.pi * k * n )/ N)
            sumatoria = sumatoria + xn[n] * exponencial

        Xk[k] = sumatoria 
    return Xk

###################### Pregunta e #######################################################

#Definir los valores de N
valores_N = [10**2, 10**3, 10**4, 10**5]
#valores_N = [10**2, 10**3]
#Realizar el calculo del tiempo de ejecución de la implementación directa DFT
for N in valores_N:
    #Definir la señal 
    xn = señal_discreta(f1=10, f2=20, t_inicial=0, t_final=1, N=N)
    #Comenzar con la medición del tiempo
    inicio_tiempo_definicion = time.perf_counter()
    Xk = dft_definicion(xn)
    #Detener la medición del tiempo
    fin_tiempo_definicion = time.perf_counter()
    #Calcular tiempo
    tiempo_definicion = fin_tiempo_definicion - inicio_tiempo_definicion
    print(f"El tiempo de ejecución para N={N} es {tiempo_definicion}s con la implementación directa de la DFT")

#Realizar el calculo del tiempo de ejecución de la implementación del algoritmo FFT
    #Comenzar con la medición del tiempo
    inicio_tiempo_fft = time.perf_counter()
    Xk_algoritmo = np.fft.fft(xn)
     #Detener la medición del tiempo
    fin_tiempo_fft = time.perf_counter()
    #Calcular tiempo
    tiempo_fft = fin_tiempo_fft - inicio_tiempo_fft
    print(f"El tiempo de ejecución para N={N} es {tiempo_fft}s con la implementación del algoritmo FFT")

    
