import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.animation as animation

#Definir las variables entregadas
m = 100 #masa misiles
rho = 1.225 #densidad del aire
Cd = 0.3 #coeficiente de arrastre
A = 0.05 #area transversal misil
g = 9.8 #gravedad
velocidad_angular = 7.27e-5 #velocidad angular de la Tierra en rad/s
latitud = np.radians(45)
d_tol = 10 #distancia para colisión
#realizar la definición de la función para calcular las ecuaciones de movimiento
def ecuaciones_movimiento(t, datos):
    #definir las variables relacionadas con la fuerza de gravedad
    fuerza_peso = np.array([0, 0, -m * g ])
    #definir las variables relacionadas con la fuerza de roce del aire
    velocidad = datos[3:6] #Los primeros 3 datos son posición y los siguientes 3 son la velocidad
    magnitud_velocidad = np.linalg.norm(velocidad)
    fuerza_roce = (-0.5 * rho * Cd * A  * magnitud_velocidad * velocidad)
    #definir las variables relacionadas con la rotación de la Tierra
    #escribir la velocidad en termino de los angulos
    vector_omega = np.array([0, velocidad_angular * np.cos(latitud), velocidad_angular * np.sin(latitud)])
    fuerza_rotacion = 2 * np.cross(vector_omega, velocidad)
    #definir sumatoria fuerzas
    suma_fuerzas = fuerza_peso + fuerza_roce + fuerza_rotacion
    #calcular aceleración
    aceleracion = suma_fuerzas / m
    #agregar a la lista la aceleracion
    return np.concatenate((velocidad, aceleracion))

#Definir el suelo para que no siga cayendo el misil despues de pasar por cero
def suelo(t, datos):
    return datos[2] #obtiene el valor de z
suelo.terminal = True
suelo.direction = -1 #solo se activa cuando el misil esta cayendo

### Misil 1 que es lanzado en t=0 ###
#Definir las condiciones iniciales
r1_0 = np.array([0, 0, 0]) #posicion inicial
rapidez_inicial_1 = 500 #rapidez inicial
theta1 = np.radians(45) #angulo de elevacion
psi1 = np.radians(30) #azimut
#velocidad inicial en terminos del angulo
v1_0 = np.array([rapidez_inicial_1 * np.cos(theta1) * np.cos(psi1), rapidez_inicial_1 * np.cos(theta1) * np.sin(psi1), rapidez_inicial_1 * np.sin(theta1)])
#agregar a la lista la posición y velocidad inicial
inicial_misil_1 = np.concatenate((r1_0, v1_0))
#Realizar integración numérica para el misil 1
trayectoria_misil_1 = solve_ivp(fun=ecuaciones_movimiento, t_span=(0, 100), y0=inicial_misil_1, events=suelo, dense_output=True, max_step=0.1)


### Misil 2 que es lanzado en t=10 ###
tau=10 #tiempo lanzamiento misil 2
#Utilizo las variables calculadas en la pregunta c
rapidez_inicial_2 = 330
theta2 = np.radians(69)
psi2 = np.radians(52)
#posicion inicial
r2_0 = np.array([5000, 2000, 0]) 
#velocidad inicial en terminos del angulo
v2_0 = np.array([rapidez_inicial_2 * np.cos(theta2) * np.cos(psi2), rapidez_inicial_2 * np.cos(theta2) * np.sin(psi2), rapidez_inicial_2 * np.sin(theta2)])
#agregar a la lista la posición y velocidad inicial
inicial_misil_2 = np.concatenate((r2_0, v2_0))
#Realizar integración numérica para el misil 2
trayectoria_misil_2 = solve_ivp(fun=ecuaciones_movimiento, t_span=(tau, 200), y0=inicial_misil_2, events=suelo, dense_output=True, max_step=0.1)
#Crear un arreglo para el tiempo desde que es lanzado hasta que el misil 1 cae
tiempo_analisis = np.linspace(tau, trayectoria_misil_1.t[-1], 500)
#Extraer las posiciones de los misiles
posicion_misil_1 = trayectoria_misil_1.sol(tiempo_analisis)[0:3]
posicion_misil_2 = trayectoria_misil_2.sol(tiempo_analisis)[0:3]
#Calcular la distancia 
distancia_mejor = np.linalg.norm(posicion_misil_1 - posicion_misil_2, axis=0)
#Definir el indice en donde chocan
indice_choque = np.argmin(distancia_mejor)
#Calcular el tiempo  y distancia de ese indice
tiempo_choque = tiempo_analisis[indice_choque]


################# Pregunta f #####################
#Crear los fotogramas para la animación
num_frames = 200
tiempo_animacion = np.linspace(0, tiempo_choque, num_frames)

#Definir las posiciones para cada fotograma
posicion_misil_1_animacion = trayectoria_misil_1.sol(tiempo_animacion)[0:3]
#Para que solamente comienze en tau=10 se realiza un ciclo for
posicion_misil_2_animacion = np.zeros((3, num_frames))

for i, t in enumerate(tiempo_animacion): #enumerate para que entregue i t
    if t < tau:
        posicion_misil_2_animacion[:, i] = r2_0 #misil 2 no se mueve
    else:
        posicion_misil_2_animacion[:, i] = trayectoria_misil_2.sol(t)[0:3] #misil 2 se mueve

#Funciones animación
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
linea_misil_1, = ax.plot([], [], [], color='blue', label='Misil 1')
punto_misil_1, = ax.plot([], [], [], marker='o', color='blue')
linea_misil_2, = ax.plot([], [], [], color='red', label='Misil 2')
punto_misil_2, = ax.plot([], [], [], marker='o', color='red')

ax.legend()
#Para arreglar el problema del zoom en la animación se realiza una fijación
# 1. Calcular hasta dónde llegan los misiles para fijar la caja 3D
lim_x = max(np.max(posicion_misil_1_animacion[0]), np.max(posicion_misil_2_animacion[0])) + 500
lim_y = max(np.max(posicion_misil_1_animacion[1]), np.max(posicion_misil_2_animacion[1])) + 500
lim_z = max(np.max(posicion_misil_1_animacion[2]), np.max(posicion_misil_2_animacion[2])) + 500

ax.set_xlim([0, lim_x])
ax.set_ylim([0, lim_y])
ax.set_zlim([0, lim_z])

ax.set_xlabel('X [m]', labelpad=10)
ax.set_ylabel('Y [m]', labelpad=10)
ax.set_zlabel('Z [m]', labelpad=10)

plt.tight_layout()

#Definir la funcion que va a actualizar cada fotograma
def actualizar(frame):
    #Actualizar trayectorias
    linea_misil_1.set_data(posicion_misil_1_animacion[0, :frame], posicion_misil_1_animacion[1, :frame])
    linea_misil_1.set_3d_properties(posicion_misil_1_animacion[2, :frame])
    punto_misil_1.set_data([posicion_misil_1_animacion[0, frame]], [posicion_misil_1_animacion[1, frame]])
    punto_misil_1.set_3d_properties([posicion_misil_1_animacion[2, frame]])
    
    linea_misil_2.set_data(posicion_misil_2_animacion[0, :frame], posicion_misil_2_animacion[1, :frame])
    linea_misil_2.set_3d_properties(posicion_misil_2_animacion[2, :frame])
    punto_misil_2.set_data([posicion_misil_2_animacion[0, frame]], [posicion_misil_2_animacion[1, frame]])
    punto_misil_2.set_3d_properties([posicion_misil_2_animacion[2, frame]])

    return linea_misil_1, punto_misil_1, linea_misil_2, punto_misil_2

#Generar la animación
animacion = animation.FuncAnimation(fig, actualizar, frames=num_frames, interval=100, blit=False)
plt.show()