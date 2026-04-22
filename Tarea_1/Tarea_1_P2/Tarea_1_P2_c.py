import numpy as np
import matplotlib.pyplot as plt

#definir la señal
def señal_discreta(f1, f2, t_inicial, t_final, N):
    #definir el tiempo
    tn = np.linspace(t_inicial, t_final, N)
    #definir xn
    xn = np.sin(2*np.pi*f1*tn) + 0.5*np.sin(2 * np.pi*f2*tn)
    return xn

#########################################################################

#Calcular la Tranformada de Fourier Discreta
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

############## Pregunta c ########################################################
#evaluar valores para graficar
xn = señal_discreta(f1=10, f2=20, t_inicial=0, t_final=1, N=100)
Xk = dft_definicion(xn)

#calcular la magnitud
magnitud = np.abs(Xk)

#Crear grafica
plt.figure(figsize=(10,6))
plt.plot(magnitud,color='blue')

plt.title('Magnitud de la Transformada de Fourier Discreta')
plt.xlabel('k')
plt.ylabel('|X[k]|')

plt.show()