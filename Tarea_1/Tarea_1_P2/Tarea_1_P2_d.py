import numpy as np

#Utilizando la definición de xn
def señal_discreta(f1, f2, t_inicial, t_final, N):
    #definir el tiempo
    tn = np.linspace(t_inicial, t_final, N)
    #definir xn
    xn = np.sin(2*np.pi*f1*tn) + 0.5*np.sin(2 * np.pi*f2*tn)
    return xn
#Calcular la transformada usando numpy directamente
xn = señal_discreta(f1, f2, t_inicial, t_final, N)
Xk_algoritmo = np.fft.fft(xn)
