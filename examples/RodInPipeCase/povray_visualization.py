from svt import (
    PovrayScene,
    DefaultAppearence,
)
import pickle as pk


data_path = "data/rod_in_pipe.dat"  # Path to the simulation data
with open(data_path, "rb") as fptr:
    data = pk.load(fptr)

# create new scene
class RodInPipeAppearence(DefaultAppearence):
    def __init__(self) -> None:
        self.background_color = [0, 0, 0]

    def static_mesh(self, name):
        texture_path = None
        normal_path = None
        color = [1, 1, 1, 0.5]
        smooth_triangle = False
        return texture_path, normal_path, color, smooth_triangle


scene = PovrayScene(FPS=20, appearence=RodInPipeAppearence())

# Add side viewpoint
side_location = [-100e-3, 0, 0]
side_camera_id = scene.add_camera(
    location=side_location,
    angle=30,
    look_at=[0.0, 0.0, 0.0],
    sky=[0, 0, 1],
    name="side",
)

# add light
scene.add_light(
    camera_id=side_camera_id,
    location=side_location,
    color=[1, 1, 1],
)


# add simulation objects
scene.add_simulation_data(data=data)

# render scene
if __name__ == "__main__":
    scene.render_video(
        output_images_directory="data",
        rendering_name="rod_in_pipe",
        multiprocessing_flag=True,
    )
