import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt 


def hamiltoniano(J,B,N):
    #definir la matriz de pauli
    sigma_x = np.array([[0,1],[1,0]])
    sigma_z = np.array([[1,0],[0,-1]])
    identidad = np.array([[1,0],[0,1]])

    #crear el hamiltoniano en blanco y la dimensión
    dimension = 2**N
    H = np.zeros((dimension, dimension))

    #definir el operador, primero definir la posición
    def operador_sigma(j,matriz_pauli):
        if j == 0:
           operador = matriz_pauli
        else:
            operador = identidad
        
        #multiplición tensorial
        for k in range(1, N):
            if k == j:
                operador = np.kron(operador, matriz_pauli)
            else:
                operador = np.kron(operador, identidad)
        return operador

    
    #calcular la sumatoria de interaccion
    for i in range(N-1):
        sigma_i = operador_sigma(i, sigma_x)
        sigma_i_1 = operador_sigma(i+1, sigma_x)
        #calcular H parte interaccion
        H = H + J * (sigma_i @ sigma_i_1)

    #calcular la sumatoria campo transversal
    for i in range(N):
        sigma_i_b = operador_sigma(i, sigma_z)
        #calcular H parte campo transversal
        H = H + B * sigma_i_b

#Devolver hamiltoniano
    return H


############## Pregunta c ###############################################

#Definir el tiempo discreto
def delta_t(n_delta, dt):
    timeArray = []
    for k in range(n_delta):
        timeArray.append(k*dt)
    return np.array(timeArray)

#Definir la simulación
def simulacion_evolucion(J, B, N, dt, n_delta):
    #definir estado inicial
    down = np.array([0, 1])
    estado_inicial = down
    for i in range (N-1):
        estado_inicial = np.kron(estado_inicial, down)

#calcular el operador de evolución
    H= hamiltoniano(J, B, N)
    #definir exponencial
    exponencial = -1j * H * dt
    U = expm(exponencial)

#Calcular la evolución del estado
    #llamar a la funcion temporal
    timeArray = delta_t(n_delta, dt)
    #lista vacia para guardar 
    lista_estados = []
    estado_actual = estado_inicial.copy()
    for t in timeArray:
        lista_estados.append(estado_actual)
        
        #evolucionar
        estado_actual = U @ estado_actual
    return timeArray, estado_inicial, lista_estados

#Calcular la probabilidad de retornar al estado inicial
def probabilidad_retorno(lista_estados, estado_inicial):
    probabilidades = []
    
    for estado_t in lista_estados:
        #calcular braket
        braket = np.vdot(estado_inicial, estado_t)
        #definir la probabilidad
        probabilidad = np.abs(braket)**2
        probabilidades.append(probabilidad)
    return probabilidades

#Graficar la probabilidad de retorno al estado inicial
N = 4
dt = 1
n_delta = 100

#Separar por casos:

#B/J<<1
J1 = 10
B1 = 0.1
t1, estado_inicial1, lista_estados1 = simulacion_evolucion(J1, B1, N, dt, n_delta)
probabilidad_1 = probabilidad_retorno(lista_estados1, estado_inicial1)

#B/J=1
J2 = 1
B2 = 1
t2, estado_inicial2, lista_estados2 = simulacion_evolucion(J2, B2, N, dt, n_delta)
probabilidad_2 = probabilidad_retorno(lista_estados2, estado_inicial2)

#B/J>>1
J3 = 0.1
B3 = 10
t3, estado_inicial3, lista_estados3 = simulacion_evolucion(J3, B3, N, dt, n_delta)
probabilidad_3 = probabilidad_retorno(lista_estados3, estado_inicial3)

plt.plot(t1, probabilidad_1, label="B/J << 1", color="blue")
plt.plot(t2, probabilidad_2, label="B/J == 1", color="orange")
plt.plot(t3, probabilidad_3, label="B/J >> 1", color="green")

plt.xlabel("Tiempo (t)")
plt.ylabel("Probabilidad de retorno p(t)")
plt.legend()
plt.show()