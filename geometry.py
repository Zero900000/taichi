import threading
import tkinter as tk
from tkinter import ttk
import taichi as ti

ti.init(arch=ti.gpu)

point3d = ti.types.struct(x=ti.f32, y=ti.f32, z=ti.f32)

# the data that Tkinter will write to and Taichi will use to generate the points and post rotation point
shared_state = {
    'start': (1.0, 5.0, 0.0),
    'anchor': (1.0, 1.0, 1.0),
    'axis': (0.0, 0.0, 1.0),
    'angle': 90.0,
    'cam_pos': [0.0, 0.0, 6.0],
    'cam_look': [0.0, 0.0, 0.0],
    'lock': threading.Lock()
}


@ti.func
def vec3(p: point3d) -> ti.math.vec3:
    return ti.math.vec3(p.x, p.y, p.z)


@ti.func
def point3(v: ti.math.vec3) -> point3d:
    return point3d(x=v.x, y=v.y, z=v.z)


@ti.func
def rotate_point_around_axis(p: point3d, angle_deg: ti.f32, anchor: point3d, axis: point3d) -> point3d:
    angle_rad = ti.math.radians(angle_deg)
    k = vec3(axis).normalized()
    p_rel = vec3(p) - vec3(anchor)

    cos_theta = ti.cos(angle_rad)
    sin_theta = ti.sin(angle_rad)

    rotated = p_rel * cos_theta + k.cross(p_rel) * sin_theta + k * k.dot(p_rel) * (1 - cos_theta)
    return point3(rotated + vec3(anchor))


points_field = ti.Vector.field(3, dtype=ti.f32, shape=3)  # start, anchor, rotated
colors_field = ti.Vector.field(3, dtype=ti.f32, shape=3) # Colors in RGB



@ti.kernel
def rotation_and_update(sx: ti.f32, sy: ti.f32, sz: ti.f32,
                        angle: ti.f32,
                        ax: ti.f32, ay: ti.f32, az: ti.f32,
                        ux: ti.f32, uy: ti.f32, uz: ti.f32):
    start = point3d(sx, sy, sz)
    anchor = point3d(ax, ay, az)
    axis = point3d(ux, uy, uz)

    rotated = rotate_point_around_axis(start, angle, anchor, axis)

    points_field[0] = ti.Vector([start.x, start.y, start.z])  # start
    points_field[1] = ti.Vector([anchor.x, anchor.y, anchor.z])  # anchor
    points_field[2] = ti.Vector([rotated.x, rotated.y, rotated.z])  # post-rotation
    colors_field[0] = ti.Vector([1.0, 0.0, 0.0])  # red start
    colors_field[1] = ti.Vector([0.0, 1.0, 0.0])  # green anchor
    colors_field[2] = ti.Vector([1.0, 1.0, 1.0])  # blue post-rotation


def launch_tk(shared_state):
    root = tk.Tk()
    root.title("Taichi Controls")

    def make_spinbox(label, row, init, rng=(-100, 100), step=0.1):
        ttk.Label(root, text=label).grid(row=row, column=0, sticky="e")
        var = tk.DoubleVar(value=init)
        spin = tk.Spinbox(root, from_=rng[0], to=rng[1], increment=step,
                          textvariable=var, width=8)
        spin.grid(row=row, column=1)
        return var

    start_pointx = make_spinbox("Start X", 0, 0.0)
    start_pointy = make_spinbox("Start Y", 1, 0.0)
    start_pointz = make_spinbox("Start Z", 2, 0.0)
    anchor_pointx = make_spinbox("Anchor X", 3, 0.0)
    anchor_pointy = make_spinbox("Anchor Y", 4, 0.0)
    anchor_pointz = make_spinbox("Anchor Z", 5, 0.0)
    axis_x = make_spinbox("Axis X", 6, 0.0, (-1, 1))
    axis_y = make_spinbox("Axis Y", 7, 1.0, (-1, 1))
    axis_z = make_spinbox("Axis Z", 8, 0.0, (-1, 1))
    angle = make_spinbox("Angle°", 9, 45.0, (-360, 360), step=1)

    def update_state(*args):
        with shared_state['lock']:
            shared_state['start'] = (start_pointx.get(), start_pointy.get(), start_pointz.get())
            shared_state['anchor'] = (anchor_pointx.get(), anchor_pointy.get(), anchor_pointz.get())
            shared_state['axis'] = (axis_x.get(), axis_y.get(), axis_z.get())
            shared_state['angle'] = angle.get()

    for var in [start_pointx, start_pointy, start_pointz, anchor_pointx, anchor_pointy, anchor_pointz, axis_x, axis_y,
                axis_z, angle]:
        var.trace_add("write", update_state)

    root.mainloop()


def running(shared_state):
    # Main 3D rendering
    window = ti.ui.Window("3D Multi-Plane Grid Viewer", (1024, 1024), vsync=True)
    canvas = window.get_canvas()
    scene = ti.ui.Scene()
    camera = ti.ui.Camera()

    # Grid settings
    grid_half = 10
    grid_count = grid_half * 2 + 1

    # Allocate separate fields for each plane
    xy_vertices = ti.Vector.field(3, dtype=ti.f32, shape=grid_count * 4)
    xz_vertices = ti.Vector.field(3, dtype=ti.f32, shape=grid_count * 4)
    yz_vertices = ti.Vector.field(3, dtype=ti.f32, shape=grid_count * 4)
    move_speed = 0.2
    zoom_speed = 0.3
    @ti.kernel
    def generate_grids():
        for i in range(grid_count):
            v = i - grid_half
            # XY plane
            vi = i * 2
            xy_vertices[vi] = ti.Vector([v, -grid_half, 0.0])
            xy_vertices[vi + 1] = ti.Vector([v, grid_half, 0.0])
            hj = (grid_count + i) * 2
            xy_vertices[hj] = ti.Vector([-grid_half, v, 0.0])
            xy_vertices[hj + 1] = ti.Vector([grid_half, v, 0.0])
            # XZ plane
            vi2 = i * 2
            xz_vertices[vi2] = ti.Vector([v, 0.0, -grid_half])
            xz_vertices[vi2 + 1] = ti.Vector([v, 0.0, grid_half])
            hj2 = (grid_count + i) * 2
            xz_vertices[hj2] = ti.Vector([-grid_half, 0.0, v])
            xz_vertices[hj2 + 1] = ti.Vector([grid_half, 0.0, v])
            # YZ plane
            vi3 = i * 2
            yz_vertices[vi3] = ti.Vector([0.0, v, -grid_half])
            yz_vertices[vi3 + 1] = ti.Vector([0.0, v, grid_half])
            hj3 = (grid_count + i) * 2
            yz_vertices[hj3] = ti.Vector([0.0, -grid_half, v])
            yz_vertices[hj3 + 1] = ti.Vector([0.0, grid_half, v])

    generate_grids()
    while window.running:
        with shared_state['lock']:
            sx, sy, sz = shared_state['start']
            ax, ay, az = shared_state['anchor']
            ux, uy, uz = shared_state['axis']
            angle = shared_state['angle']
            cam_pos = list(shared_state['cam_pos'])
            cam_look = list(shared_state['cam_look'])

        for e in window.get_events():
            pass  # flushing input from get_events so the following inputs actually get read and used

        # Camera control
        if window.is_pressed('a'):
            cam_pos[0] -= move_speed  # move left
        if window.is_pressed('d'):
            cam_pos[0] += move_speed  # move right
        if window.is_pressed('r'):
            cam_pos[1] += move_speed  # move up
        if window.is_pressed('f'):
            cam_pos[1] -= move_speed  # move down
        if window.is_pressed('w'):
            cam_pos[2] -= zoom_speed  # zoom in
        if window.is_pressed('s'):
            cam_pos[2] += zoom_speed  # zoom out

        with shared_state['lock']:
            shared_state['cam_pos'] = cam_pos  # store updated position


        # Update rotation and draw
        rotation_and_update(sx, sy, sz, angle, ax, ay, az, ux, uy, uz)
        camera.position(*cam_pos)
        camera.lookat(*cam_look)
        camera.up(0.0, 1.0, 0.0)
        scene.set_camera(camera)
        scene.ambient_light((0.9, 0.9, 0.9))
        scene.lines(xy_vertices, width=1.0, color=(0.0, 0.0, 1.0))
        scene.lines(xz_vertices, width=1.0, color=(0.75, 0.5, 0.5))
        scene.lines(yz_vertices, width=1.0, color=(0.0, 1.0, 0.0))
        scene.particles(points_field, radius=0.1, per_vertex_color=colors_field)
        canvas.scene(scene)
        window.show()

if __name__ == "__main__":
    # Running Taichi in a separate thread to make it run in time with the Tkinter so both are responsive
    t = threading.Thread(target=running, args=(shared_state,), daemon=True)
    t.start()

    # Launch Tkinter UI
    launch_tk(shared_state)

# for later:
"""@ti.func
def dilate_point(p: point3d, factor: ti.f32, center: point3d) -> point3d:
    new_x = center.x + factor * (p.x - center.x)
    new_y = center.y + factor * (p.y - center.y)
    new_z = center.z + factor * (p.z - center.z)
    return point3d(x=new_x, y=new_y, z=new_z)

@ti.kernel
def dilate(point: point3d, factor2: float,
           center: point3d):
    p3 = point3d(x=x, y=y, z=z)
    center = point3d(x=anchorx, y=anchory, z=anchorz)
    dilated = dilate_point(p3, factor2, center)
    print("Dilated:\n", "x:", dilated.x, "y:", dilated.y, "z:", dilated.z)
"""
