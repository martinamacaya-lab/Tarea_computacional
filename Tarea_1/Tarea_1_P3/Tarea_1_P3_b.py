import numpy as np
from scipy.integrate import solve_ivp

###################3 Pregunta a ###################################
#Definir las variables entregadas
m = 100 #masa misiles
rho = 1.225 #densidad del aire
Cd = 0.3 #coeficiente de arrastre
A = 0.05 #area transversal misil
g = 9.8 #gravedad
velocidad_angular = 7.27e-5 #velocidad angular de la Tierra en rad/s
latitud = np.radians(45)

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



################ Pregunta b ####################################

#Extraer la información del misil 1
tiempo_vuelo = trayectoria_misil_1.t
posicion_misil_1_x = trayectoria_misil_1.y[0]
posicion_misil_1_y = trayectoria_misil_1.y[1]
posicion_misil_1_z = trayectoria_misil_1.y[2]

tiempo_vuelo_total = tiempo_vuelo[-1]
impacto_misil_1 = (posicion_misil_1_x[-1], posicion_misil_1_y[-1], posicion_misil_1_z[-1])

print(f"Tiempo de vuelo del misil 1: {tiempo_vuelo_total} segundos")
print(f"Impacto del misil 1 (x,y,z): ({impacto_misil_1[0]}, {impacto_misil_1[1]}, {impacto_misil_1[2]}) metros")
