import math
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as anim
from functools import partial
#from matplotlib.colors import BoundaryNorm, ListedColormap

# config
n_boids = 400
sense_radius_max = 1
sense_radius_min = 0.05
cell_size = 0.7
n_cells = 12
field_size = cell_size * n_cells
arrow_length = 0.1

separation_bias = 0.8
alignment_bias = 0.15
cohesion_bias = 0.03

turn_bias = 0.3
margin = 0.4
left_margin = margin
bottom_margin = margin
top_margin = field_size - margin
right_margin = top_margin

random_bias = 0.1

speed_max = 4
speed_min = 1


# constructor 
pos_boids = np.random.rand(n_boids,2) * field_size
vel_boids = np.random.randn(n_boids,2)

field_array = np.zeros((n_cells,n_cells),dtype=np.int16)
for i in range(n_cells):
    for j in range(n_cells):
        field_array[i,j] = i*n_cells + j

def get_wrap(fa):
    f = np.zeros((n_cells+2,n_cells+2))
    f[1:n_cells+1,1:n_cells+1] = fa
    f[0,1:-1] = f[-2,1:-1]
    f[-1,1:-1] = f[1,1:-1]
    f[1:-1,0] = f[1:-1,-2]
    f[1:-1,-1] = f[1:-1,1]
    f[0,0] = f[-2,-2]
    f[-1,0] = f[1,-2]
    f[0,-1] = f[-2,1]
    return f

field_array_wrap = get_wrap(field_array)
#print(field_array_wrap)
#print(pos_boids)
#print(vel_boids)

def get_neighbor_cells(cell:int,only:bool=True):
    row = cell // n_cells
    col = cell - row * n_cells
    r, c = row + 1, col + 1

    n = field_array_wrap[r-1,c]
    s = field_array_wrap[r+1,c]
    e = field_array_wrap[r,c+1]
    w = field_array_wrap[r,c-1]
    nw = field_array_wrap[r-1,c-1]
    ne = field_array_wrap[r-1,c+1]
    sw = field_array_wrap[r+1,c-1]
    se = field_array_wrap[r+1,c+1]

    if only:
        return np.array([n,s,e,w,nw,ne,sw,se],dtype=np.int32)
    else:
        return np.array([n,s,e,w,nw,ne,sw,se,cell],dtype=np.int32)

def sort_boids(pos,fa):
    cell_to_boid = [[]]*(n_cells**2)
    boid_to_cell = [[]]*n_boids
    for i in range(n_boids):
        x,y = pos[i]
        x_coord = int(x)
        y_coord = int(y)
        cell = fa[n_cells-1-y_coord][x_coord]
        #print(i,x_coord,y_coord,cell)
        cell_to_boid[cell] = cell_to_boid[cell] + [i]
        #print(i,cell_to_boid)
        boid_to_cell[i] = cell
        #print(b)
        #print()
    return cell_to_boid, boid_to_cell

def get_neighbor_boids(boid:int,ce_to_bo,bo_to_ce,method='cells'):
    neighbor_boids = []
    if method == 'cells':
        host_cell = bo_to_ce[boid]
        neighbor_cells = get_neighbor_cells(host_cell,only=False)
        for cell in neighbor_cells:
            neighbor_boids += ce_to_bo[cell]
        #neighbor_boids.remove(boid)
    elif method == 'nbody':
        for other in range(n_boids):
            if get_relation(boid,other) < sense_radius_max:
                neighbor_boids.append(other)
    else: exit()
    return neighbor_boids

def get_relation(boid:int,other:int):
    x1,y1 = pos_boids[boid]
    x2,y2 = pos_boids[other] 
    dx = x2-x1
    dy = y2-y1
    dist_squared = dx ** 2 + dy ** 2
    return dist_squared

def compute_accel(boid:int,ce_to_bo,bo_to_ce):
    neighboring_boids = get_neighbor_boids(boid,ce_to_bo,bo_to_ce)
    close_pos = np.zeros(2)
    avg_vel = np.zeros(2)
    avg_pos = np.zeros(2)
    n_in_range = 0

    for other in neighboring_boids:
        ds = get_relation(boid,other)
    
        if ds < sense_radius_max:

            # separation
            if ds < sense_radius_min:
                close_pos += (pos_boids[boid] - pos_boids[other])

            else: # sense_radius_min < ds < sense_radius_max
                n_in_range += 1
                avg_vel += vel_boids[other] # alignment
                avg_pos += pos_boids[other] # cohesion

    vel_boids[boid] += close_pos*separation_bias # separation

    if n_in_range > 0:

        # alignment
        avg_vel /= n_in_range
        vel_boids[boid] += (avg_vel-vel_boids[boid])*alignment_bias

        # cohesion
        avg_pos /= n_in_range
        vel_boids[boid] += (avg_pos-pos_boids[boid])*cohesion_bias

    vel_boids[boid] += np.random.randn(2)*random_bias

    if pos_boids[boid,0] < left_margin:
        vel_boids[boid,0] += turn_bias
    if pos_boids[boid,0] > right_margin:
        vel_boids[boid,0] -= turn_bias
    if pos_boids[boid,1] > top_margin:
        vel_boids[boid,1] -= turn_bias
    if pos_boids[boid,1] < bottom_margin:
        vel_boids[boid,1] += turn_bias

    speed = vel_boids[boid,0]**2 + vel_boids[boid,1]**2
    if speed > speed_max:
        vel_boids[boid] *= speed_max/speed
    elif speed < speed_min:
        vel_boids[boid] *= speed_min/speed

    

def compute_accel_all():
    cell_to_boid, boid_to_cell = sort_boids(pos_boids,field_array)
    for boid in range(n_boids):
        compute_accel(boid,cell_to_boid,boid_to_cell)

#a, b = sort_boids(pos_boids,field_array)
#for i in range(n_boids):
#    print(i,get_neighbor_boids(i, a, b))

#print(get_neighbor_boids(0,cell_to_boid,creture_to_cell))

#print(field_array)





if False:

    plt.xlim(0,field_size)
    plt.ylim(0,field_size)
    plt.gca().set_aspect('equal')
    plt.grid(True)
    plt.scatter(pos_boids[:,0],pos_boids[:,1])


    for i in range(n_boids):
        # Add an offset so the text doesn't sit directly on the point
        plt.text(pos_boids[i,0] + 0.1, pos_boids[i,1] + 0.1, i, fontsize=10)

    plt.show()




if True:

    fig, ax = plt.subplots()

    ax.set_xlim(0, field_size)
    ax.set_ylim(0, field_size)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_facecolor("lightskyblue")
    fig.patch.set_facecolor("black")

    def normalized_arrows(vel):
        """
        Convert vel_boids into arrows of fixed length.

        Stationary particles receive a zero-length arrow.
        """
        speed = np.hypot(vel_boids[:, 0], vel_boids[:, 1])

        scale = np.divide(
            arrow_length,
            speed,
            out=np.zeros_like(speed),
            where=speed > 0,
        )

        return vel_boids * scale[:, None]

    # Create the arrows exactly once.
    initial_arrows = normalized_arrows(vel_boids)

    arrows = ax.quiver(
        pos_boids[:, 0],
        pos_boids[:, 1],
        initial_arrows[:, 0],
        initial_arrows[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        pivot="tail",
        color="k",
        width=0.001,
        headwidth=5,
        headlength=20,
        headaxislength=20)

    def draw(pos, vel):
        """
        Update the existing arrow collection rather than creating new arrows.
        """
        arrow_vectors = normalized_arrows(vel)

        # Move the arrows.
        arrows.set_offsets(pos)

        # Rotate/update the arrows.
        arrows.set_UVC(
            arrow_vectors[:, 0],
            arrow_vectors[:, 1],
        )

        # FuncAnimation needs an iterable of modified artists when blitting.
        return (arrows,)

    def update_vel_boids(pos_boids, vel_boids):
        return vel_boids

    def update_pos_boids(pos_boids, vel_boids):
        return pos_boids + vel_boids

    dt = 0.08

    def update(frame):
        global vel_boids
        # Vectorized position update.
        compute_accel_all()


        pos_boids[:] += vel_boids * dt
        #vel_boids[:,0] += np.random.rand(n_boids) * 0.01

        # Periodic boundary conditions.
        pos_boids[:, 0] = (pos_boids[:, 0] % field_size )

        pos_boids[:, 1] = (pos_boids[:, 1] % field_size)

        return draw(pos_boids, vel_boids)

    def init():
        return draw(pos_boids, vel_boids)

    animation = anim.FuncAnimation(
        fig,
        update,
        init_func=init,
        interval=33,           # approximately 30 requested updates per second
        blit=True,
        cache_frame_data=False,
    )

    plt.show()

    #plt.scatter(pos_boids[:,0],pos_boids[:,1])
    #plt.show()

