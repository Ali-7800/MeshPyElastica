from mesh_pyelastica import (
    PovrayScene,
    constant_appearence_function,
)
import numpy as np
import pickle as pk

            
data_path = "data/snake.dat"  # Path to the simulation data
with open(data_path, "rb") as fptr:
    data = pk.load(fptr)
times = np.array(data["time"])  # shape: (timelength)

#create new scene
scene = PovrayScene(
    FPS = 20,
    times = times,
    background_color = [1.0,1.0,1.0],
)

# Add side viewpoint
side_camera_id = scene.add_camera(
    location=[3.0, 3.0, 5.0],
    angle=30,
    look_at=[0.0, 0.0, 0.0],
    sky=[-1, 0, 0],
    name="side",
)

scene.add_light(
    camera_id = side_camera_id,
    location = [3.0, 3.0, 5.0],
    color = [1,1,1],
)

# Add top viewpoint
top_camera_id = scene.add_camera(
    location=[0.0, 0.0, 20.0],
    angle=30,
    look_at=[0.0, 0.0, 0.0],
    sky=[-1, 0, 0],
    name="top",
)

scene.add_light(
    camera_id = top_camera_id,
    location = [0.0, 0.0, 20.0],
    color = [1,1,1],
)

#add sunlight
scene.add_light(
    camera_id=scene.camera_ids,
    location = [1500, 2500, -1000],
    color = [1,1,1],
)


#add objects
scene.add_rod(
    rod_data = data["snake_data"],
    appearence_function = constant_appearence_function(0.45,0.39,1,0)
)

scene.add_mesh(
    mesh_data = data["mesh_surface_data"],
    static=True,
    color=[199/255,77/255,50/255,0],
)

#render scene
scene.render_frames(
    output_images_directory = "data",
    frames = [0,scene.total_frame]    
)
# scene.render_video(
#     output_images_directory = "data",
#     rendering_name="snake_on_simple_mesh_surface"
# )