import numpy as np
from scipy.integrate import solve_ivp

######################### Pregunta a ################################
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

########################## Pregunta c ###################
### Misil 2 que es lanzado en t=10 ###

tau=10 #tiempo lanzamiento misil 2
#tiempos donde viajan los misiles
tiempo_vuelo = np.linspace(tau, trayectoria_misil_1.t[-1], 200)
posicion_misil_1 = trayectoria_misil_1.sol(tiempo_vuelo)[0:3] 

#Función para definir el misil 2
def misil_2(rapidez_inicial_2, theta2, psi2):
    #posicion inicial
    r2_0 = np.array([5000, 2000, 0]) 
    #Angulos en readianes
    theta2 = np.radians(theta2)
    psi2 = np.radians(psi2)
    #velocidad inicial en terminos del angulo
    v2_0 = np.array([rapidez_inicial_2 * np.cos(theta2) * np.cos(psi2), rapidez_inicial_2 * np.cos(theta2) * np.sin(psi2), rapidez_inicial_2 * np.sin(theta2)])
    #agregar a la lista la posición y velocidad inicial
    inicial_misil_2 = np.concatenate((r2_0, v2_0))
    #Realizar integración numérica para el misil 2
    trayectoria_misil_2 = solve_ivp(fun=ecuaciones_movimiento, t_span=(tau, 200), y0=inicial_misil_2, events=suelo, dense_output=True, max_step=0.1)
    return trayectoria_misil_2

#Crear variables para guardar el valor más cercano
mejor_distancia = float('inf')
mejores_valores = {'rapidez_inicial_2':0, 'theta2':0, 'psi2':0}

#Definir rangos, ya corrí el codigo muchas veces para encontrar rangos más pequeños o se demoraría mucho el codigo
#La primera vez: (rapidez inicial del misil 2: 300, theta2: 60, psi2: 40, distancia minima: 70)
#La segunda vez: (rapidez inicial del misil 2: 340, theta2: 70, psi2: 55, distancia minima: 62)
# La tercera vez: (rapidez inicial del misil 2: 330, theta2: 69, psi2: 52, distancia minima: 6.7)
rango_rapidez_inicial_2 = np.arange(330, 332, 1) 
rango_theta2 = np.arange(68, 70, 1) 
rango_psi2 = np.arange(51, 53, 1) 

#Realizar ciclos con for para recorrer los rangos
#for para la rapidez
for v2_prueba in rango_rapidez_inicial_2:
    #for para theta2
    for theta2_prueba in rango_theta2:
        #for para psi2
        for psi2_prueba in rango_psi2:
            #angulos en radianes
            theta2_prueba_rad = np.radians(theta2_prueba)
            psi2_prueba_rad = np.radians(psi2_prueba)
            #Trayectoria del misil 2
            trayectoria_misil_2 = misil_2(v2_prueba, theta2_prueba, psi2_prueba)

            #La primera opcion que puede ocurrir es calcular la distancia minima
            try:
                #Calcular la posición en el mismo tiempo que el misil 1
                posicion_misil_2 = trayectoria_misil_2.sol(tiempo_vuelo)[0:3]

                #Calcular la distancia entre los misiles
                distancia = np.linalg.norm(posicion_misil_1 - posicion_misil_2, axis=0)
                #calcular la distancia minima
                distancia_minima = np.min(distancia)

                #Cuando encuentra un choque o una menor distancia se debe guardar
                if distancia_minima < mejor_distancia:
                    mejor_distancia = distancia_minima
                    mejores_valores['rapidez_inicial_2'] = v2_prueba
                    mejores_valores['theta2'] = theta2_prueba
                    mejores_valores['psi2'] = psi2_prueba

            #Segunda opcion es que no encontramos esa distancia minima y cambiamos el angulo
            except ValueError:
                continue

#Imprimir los mejores valores encontrados
print(f"rapidez inicial del misil 2: {mejores_valores['rapidez_inicial_2']} m/s")
print(f"theta2: {mejores_valores['theta2']} grados")
print(f"psi2: {mejores_valores['psi2']} grados")
print(f"Distancia mínima entre los misiles: {mejor_distancia} metros")

if mejor_distancia <= d_tol:
    print("Existe colisión entre los misiles")
else:
    print("No existe colisión entre los misiles")

                