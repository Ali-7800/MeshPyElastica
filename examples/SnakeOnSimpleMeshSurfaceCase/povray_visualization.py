from svt import (
    PovrayScene,
)
import numpy as np
import pickle as pk


data_path = "data/snake.dat"  # Path to the simulation data
with open(data_path, "rb") as fptr:
    data = pk.load(fptr)

# create new scene
scene = PovrayScene(
    FPS=20,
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

# add sunlight
scene.add_light(
    camera_id=[side_camera_id, top_camera_id],
    location=[-1, -1, 1],
    color=[0.8, 0.8, 0.8],
)


# add objects
scene.add_simulation_data(data=data)

# render scene
if __name__ == "__main__":
    # scene.render_frames(
    #     output_images_directory = "data",
    #     frames = [0,scene.total_frame-1]
    # )
    scene.render_video(
        output_images_directory="data",
        rendering_name="snake_on_simple_mesh_surface",
        multiprocessing_flag=True,
    )
