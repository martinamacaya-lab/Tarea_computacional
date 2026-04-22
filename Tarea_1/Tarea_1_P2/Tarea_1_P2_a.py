import numpy as np

#definir la señal
def señal_discreta(f1, f2, t_inicial, t_final, N):
    #definir el tiempo, al comparar aparece endpoint=False
    tn = np.linspace(t_inicial, t_final, N)
    #definir xn
    xn = np.sin(2*np.pi*f1*tn) + 0.5*np.sin(2 * np.pi*f2*tn)
    return xn


