from svt import (
    PovrayScene,
    DefaultAppearence,
)
import numpy as np
import pickle as pk


data_path = "data/rod_pulling_cube.dat"  # Path to the simulation data
with open(data_path, "rb") as fptr:
    data = pk.load(fptr)

# create new scene
class CubeAppearence(DefaultAppearence):
    def __init__(self) -> None:
        DefaultAppearence.__init__(self)

    def dynamic_mesh(self, name):
        texture_path = None
        normal_path = None

        def color_func(frame):
            return [1, 0, 0, 0]  # red mesh

        smooth_triangle = False  # no smooth triangle since cube shape
        return texture_path, normal_path, color_func, smooth_triangle


scene = PovrayScene(FPS=20, appearence=CubeAppearence())

# Add camera
location = [20, 5, 0]
camera_id = scene.add_camera(
    location=location,
    angle=30,
    look_at=[0.0, 0.0, 0.0],
    sky=[0, 1, 0],
    name="",
)

# add light
scene.add_light(
    camera_id=camera_id,
    location=location,
    color=[1, 1, 1],
)


# add simulation objects
scene.add_simulation_data(data=data)

# render scene
if __name__ == "__main__":
    # scene.render_frames(
    #     output_images_directory = "data",
    #     frames = [0]
    # )
    scene.render_video(
        output_images_directory="data",
        rendering_name="rod_pulling_cube",
        multiprocessing_flag=True,
    )
