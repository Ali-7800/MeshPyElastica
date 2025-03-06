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
    multiprocessing_flag=False,
)

# Add side viewpoint
side_location = [6.0, 12.0, 5.0]
side_camera_id = scene.add_camera(
    location=side_location,
    angle=30,
    look_at=[0.0, 0.0, 0.0],
    sky=[0, 0, 1],
    name="side",
)

# Add top viewpoint
top_camera_id = scene.add_camera(
    location=[0.0, 0.0, 20.0],
    angle=30,
    look_at=[0.0, 0.0, 0.0],
    sky=[0, 0, -1],
    name="top",
)

#add sunlight
scene.add_light(
    camera_id=[side_camera_id,top_camera_id],
    location = [-1, -1, 1],
    color = [0.8,0.8,0.8],
)


#add objects
scene.add_rod(
    rod_data = data["snake_data"],
    appearence_function = constant_appearence_function(0.45,0.39,1,0)
)

scene.add_mesh(
    mesh_data = data["mesh_surface_data"],
    static=True,
    color=[1,1,1,0],
)

#render scene
# scene.render_frames(
#     output_images_directory = "data",
#     frames = [0,scene.total_frame-1]    
# )
scene.render_video(
    output_images_directory = "data",
    rendering_name="snake_on_simple_mesh_surface",
)