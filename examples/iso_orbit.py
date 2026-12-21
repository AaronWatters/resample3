import numpy as np
import H5Gizmos as gz

from resample3 import matrices
from resample3.isocolorize import IsoColorizer

from H5Gizmos.python.gz_jQuery import DeJitterCallback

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
        shape3d = input_volume.shape
        max_dimension = max(shape3d)
        self.output_size = output_size =800 #int(max_dimension / rescale)
        self.plane_shape = plane_shape = (output_size,) * 2
        self.isocolorizer = IsoColorizer(input_volume, plane_shape)
        #self.scales = (10, 1, 1)
        self.scales = (1, 1, 1.5)
        self.rotation_tracker = matrices.RotationTracker(shape3d, plane_shape, self.scales)
        #self.matrix = matrices.projection_matrix(
        #    self.input_volume.shape, plane_shape, self.scales
        #)
        self.matrix = self.rotation_tracker.matrix()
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
        '''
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
        '''
        self.intensity_slider = gz.Slider(
            minimum=self.intensity_min,
            maximum=self.intensity_max,
            step=intensity_step,
            value=intensity_default,
            on_change=self.slide,
        )
        self.intensity_slider.css(width=str(self.width) + "px")
        dash = gz.Stack([
            title,
            self.image,
            #self.x_slider,
            #self.y_slider,
            #self.z_slider,
            self.intensity_slider,
            self.info,
        ])
        dash.js_file("orbit_tracker.js")
        dash.call_when_started(self.setup)
        self.dash_widget = dash
        return dash

    def slide(self, *ignored):
        self.update()

    def setup(self):
        self.dejitter_update = DeJitterCallback(self.update)
        self.matrix = self.rotation_tracker.matrix()
        dash_proxy = self.dash_widget.proxy()
        window_proxy = self.dash_widget.window_proxy()
        image_proxy = self.image.proxy()
        image_proxy.draggable = False
        window_proxy.console.log("Image proxy set up", image_proxy)
        tracker_proxy = window_proxy.OrbitTracker.new(image_proxy, self.orbit_callback)
        self.update()

    def orbit_callback(self, payload):
        "copied from orbit_shade.py"
        action = payload.get("action")
        rotation_tracker = self.rotation_tracker
        update = self.dejitter_update
        if action == "move" or action=="move to":
            dx = payload.get("dx", 0.0)
            # Negative dy will make near voxels move up in the view
            dy = - payload.get("dy", 0.0)
            amplification = 2.0
            dx *= amplification
            dy *= amplification
            if action == "move":
                #print("Move action detected with dx:", dx, "dy:", dy)
                matrix = rotation_tracker.delta_matrix(drx=dx, dry=dy)
                return update(matrix)
            else:  # action == "move to"
                #print("Move to action detected with dx:", dx, "dy:", dy)
                rotation_tracker.update(drx=dx, dry=dy)
                matrix = rotation_tracker.matrix()
                return update(matrix)
        if action == "scroll":
            pixels = payload.get("delta", 0.0)
            #print("Scroll action detected with delta:", pixels)
            rotation_tracker.update(zoom_pixels=pixels)
            matrix = rotation_tracker.matrix()
            return update(matrix)
        raise ValueError(f"Unknown action: {action}")

    def update(self, matrix=None,*ignored):
        #rx = self.x_slider.value
        #ry = self.y_slider.value
        #rz = self.z_slider.value
        intensity = self.intensity_slider.value
        #self.matrix = matrices.projection_matrix(
        #    self.input_volume.shape, self.plane_shape, self.scales, rx=rx, ry=ry, rz=rz
        #)
        #self.matrix = self.rotation_tracker.matrix()
        if matrix is None:
            matrix = self.rotation_tracker.matrix()
        colorized = self.isocolorizer.isocolorize(intensity, matrix)
        # transpose first 2 dimensions for display
        #colorized = colorized.transpose(1, 0, 2)
        self.image.change_array(colorized, scale=False)
       # self.info.text(
       #     f"X rotation: {rx:.2f} rad  Y rotation: {ry:.2f} rad  Z rotation: {rz:.2f} rad  Intensity: {intensity:.3f}"
       # )


if __name__ == "__main__":
    subsample = False
    float_volume = input_volume.astype(np.float32)
    if subsample:
        #input_volume = float_volume[:, ::5, ::5]
        input_volume = float_volume[::2, ::2, ::2]
    else:
        input_volume = float_volume
    print("Input volume shape as float32:", input_volume.shape)
    demo = IsocolorizeDemo(input_volume, rescale=0.7)
    gz.serve(demo.dashboard().link())
