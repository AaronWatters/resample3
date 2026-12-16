import numpy as np
import H5Gizmos as gz

from resample3 import matrices
from resample3.isocolorize import IsoColorizer

def load_npz(fn):
    """
    Load a volume from a numpy npz file.
    """
    data = np.load(fn)
    # look for the first 3d volume in the file
    for key in data.keys():
        ar = data[key]
        if hasattr(ar, "shape") and len(ar.shape) == 3:
            return ar
    raise ValueError(f"No 3D volume found in {fn}")

npz_path = "labels_and_image.npz"
npz_path = "vis_male.npz"
try:
    #data = np.load(npz_path)
    input_volume = load_npz(npz_path)
except FileNotFoundError as exc:
    raise RuntimeError(f"Could not find demo input file: {npz_path}") from exc
except KeyError as exc:
    raise RuntimeError(f"Demo input file {npz_path} does not contain required key 'img'") from exc
print(f"Loaded input volume from {npz_path} with shape {input_volume.shape} and dtype {input_volume.dtype}")


class IsocolorizeDemo:

    def __init__(self, input_volume, width=1000, rescale=0.7):
        self.input_volume = input_volume
        self.width = width
        self.rescale = rescale
        max_dimension = max(input_volume.shape)
        self.output_size = output_size =800 #int(max_dimension / rescale)
        self.plane_shape = plane_shape = (output_size,) * 2
        self.isocolorizer = IsoColorizer(input_volume, plane_shape)
        #self.scales = (10, 1, 1)
        self.scales = (1, 1, 1.5)
        self.matrix = matrices.projection_matrix(
            self.input_volume.shape, plane_shape, self.scales
        )
        self.intensity_min = float(np.min(self.input_volume))
        self.intensity_max = float(np.max(self.input_volume))

    def dashboard(self):
        output_size = self.output_size
        intensity_span = self.intensity_max - self.intensity_min
        intensity_step = max(intensity_span / 200.0, 1e-6)
        intensity_default = self.intensity_min + 0.5 * intensity_span
        self.image = gz.Image(height=output_size, width=output_size)
        self.info = gz.Text("info here")
        title = "Isocolorize projection demo"
        self.x_slider = gz.Slider(
            minimum=-np.pi,
            maximum=np.pi,
            step=np.pi / 100,
            value=0.0,
            on_change=self.update,
        )
        self.x_slider.css(width=str(self.width) + "px")
        self.y_slider = gz.Slider(
            minimum=-np.pi,
            maximum=np.pi,
            step=np.pi / 100,
            value=0.0,
            on_change=self.update,
        )
        self.y_slider.css(width=str(self.width) + "px")
        self.z_slider = gz.Slider(
            minimum=-np.pi,
            maximum=np.pi,
            step=np.pi / 100,
            value=0.0,
            on_change=self.update,
        )
        self.z_slider.css(width=str(self.width) + "px")
        self.intensity_slider = gz.Slider(
            minimum=self.intensity_min,
            maximum=self.intensity_max,
            step=intensity_step,
            value=intensity_default,
            on_change=self.update,
        )
        self.intensity_slider.css(width=str(self.width) + "px")
        dash = gz.Stack([
            title,
            self.image,
            self.x_slider,
            self.y_slider,
            self.z_slider,
            self.intensity_slider,
            self.info,
        ])
        dash.call_when_started(self.update)
        self.dash_widget = dash
        return dash

    def update(self, *ignored):
        rx = self.x_slider.value
        ry = self.y_slider.value
        rz = self.z_slider.value
        intensity = self.intensity_slider.value
        self.matrix = matrices.projection_matrix(
            self.input_volume.shape, self.plane_shape, self.scales, rx=rx, ry=ry, rz=rz
        )
        colorized = self.isocolorizer.isocolorize(intensity, self.matrix)
        self.image.change_array(colorized, scale=False)
        self.info.text(
            f"X rotation: {rx:.2f} rad  Y rotation: {ry:.2f} rad  Z rotation: {rz:.2f} rad  Intensity: {intensity:.3f}"
        )


if __name__ == "__main__":
    subsample = False
    float_volume = input_volume.astype(np.float32)
    if subsample:
        input_volume = float_volume[:, ::5, ::5]
    else:
        input_volume = float_volume
    print("Input volume shape as float32:", input_volume.shape)
    demo = IsocolorizeDemo(input_volume, rescale=0.7)
    gz.serve(demo.dashboard().link())
