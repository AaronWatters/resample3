import numpy as np
import H5Gizmos as gz
from concurrent.futures import ThreadPoolExecutor
from H5Gizmos.python.gz_jQuery import DeJitterCallback
from resample3.extrude import Extruder
from resample3.maximize import Maximizer
from resample3 import matrices

npz_path = "labels_and_image.npz"
data = np.load(npz_path)
input_labels = data["labels"]
input_image = data["img"]
print(f"Loaded input volume from {npz_path} with shape {input_labels.shape} and dtype {input_labels.dtype}")
print(f"Loaded input image from {npz_path} with shape {input_image.shape} and dtype {input_image.dtype}")


class ShadeDemo:

    def __init__(self, input_labels, input_image, width=1000, rescale=0.7):
        self.input_labels = input_labels
        self.input_image = input_image
        self.width = width
        self.rescale = rescale
        shape3d = input_labels.shape
        maxshape = max(shape3d)
        self.output_size = output_size = int(maxshape / rescale)
        self.plane_shape = plane_shape = (output_size,) * 2
        self.extruder = Extruder(input_labels, shape=plane_shape, min_value=0.0)
        vmin = input_image.min()
        self.maximizer = Maximizer(input_image, shape=plane_shape, min_value=vmin)
        self.scales = (10, 1, 1)
        self.rotation_tracker = matrices.RotationTracker(shape3d, plane_shape, self.scales)
        self.update_executor = ThreadPoolExecutor(max_workers=2)
        #self.matrix = matrices.projection_matrix(
        #    self.input_labels.shape, plane_shape, self.scales
        #)
        self.matrix = self.rotation_tracker.matrix()
        unique_labels = np.unique(input_labels.astype(np.intp, copy=False))
        max_label = int(unique_labels.max(initial=0))
        self.random_colors = random_colors = np.zeros((max_label + 1, 3), dtype=np.uint8)
        '''
        random_values = np.random.default_rng().integers(
            0,
            256,
            size=(len(unique_labels), 3),
            dtype=np.uint8,
        )
        random_colors[unique_labels] = random_values
        random_colors[0] = (0, 0, 0)
        '''
        # random_colors rgb values in range 0..1.
        random_colors = np.random.default_rng().random(
            size=(len(unique_labels), 3),
            dtype=np.float32,
        )
        random_colors[0] = (0, 0, 0)
        self.random_colors = random_colors # combined below with shading to get final display colors

    def dashboard(self):
        output_size = self.output_size
        self.image = gz.Image(height=output_size, width=output_size)
        self.info = gz.Text("info here")
        title = "Positive surface projection demo"
        slider_width = str(self.width//2) + "px"
        self.mix_slider = gz.Slider(
            minimum=0,
            maximum=1,
            step=0.01,
            value=0.7,
            on_change=self.slider_changed,
        )
        self.mix_slider.css(width=slider_width)
        self.image_slider = gz.Slider(
            minimum=0,
            maximum=1,
            step=0.01,
            value=0.7,
            on_change=self.slider_changed,
        )
        self.image_slider.css(width=slider_width)
        dash = gz.Stack([
            title,
            self.image,
            #["x", self.x_slider],
            #["y", self.y_slider],
            #["z", self.z_slider],
            ["shading", self.mix_slider],
            ["image", self.image_slider],
            self.info,
        ])
        dash.js_file("orbit_tracker.js")
        dash.call_when_started(self.setup)
        self.dashboard = dash
        return dash

    def slider_changed(self, *ignored):
        self.update()

    def setup(self):
        dashboard = self.dashboard
        dash_proxy = dashboard.proxy()
        window_proxy = dashboard.window_proxy()
        image_proxy = self.image.proxy()
        self.dejitter_update = DeJitterCallback(self.update)
        image_proxy.draggable = False
        window_proxy.console.log("Image proxy set up", image_proxy)
        tracker_proxy = window_proxy.OrbitTracker.new(image_proxy, self.orbit_callback)
        #self.matrix = np.eye(4)
        self.matrix = self.rotation_tracker.matrix()
        self.update()

    def orbit_callback(self, payload):
        #("Orbit callback payload:", payload)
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
                matrix = rotation_tracker.delta_matrix(drx=dx, dry=dy)
                return update(matrix)
            else:  # action == "move to"
                rotation_tracker.update(drx=dx, dry=dy)
                matrix = rotation_tracker.matrix()
                return update(matrix)
        if action == "scroll":
            pixels = payload.get("delta", 0.0)
            rotation_tracker.update(zoom_pixels=pixels)
            matrix = rotation_tracker.matrix()
            return update(matrix)
        raise ValueError(f"Unknown action: {action}")

    def update(self, matrix=None,*ignored):
        #rx = self.x_slider.value
        #ry = self.y_slider.value
        #rz = self.z_slider.value
        #self.matrix = matrices.projection_matrix(
        #    self.input_labels.shape, self.plane_shape, self.scales, rx=rx, ry=ry, rz=rz
        #)
        if matrix is None:
            #("No matrix provided, using existing matrix.")
            matrix = self.rotation_tracker.matrix()
        #("Updating with matrix:", matrix)
        extrude_future = self.update_executor.submit(self.extruder.extrude, matrix)
        maximize_future = self.update_executor.submit(self.maximizer.maximize, matrix)
        output_image = maximize_future.result().astype(float)
        extrude_future.result()
        imax = output_image.max()
        imin = output_image.min()
        nimg = (output_image - imin) / max(imax - imin, 1e-5)
        imix = self.image_slider.value
        imix1 = 1 - imix
        output_depths = self.extruder.output_depths
        mask = self.extruder.output_plane > 0
        mask[1:] = mask[1:] & mask[:-1]
        mask[:, 1:] = mask[:, 1:] & mask[:, :-1]
        test_depths = np.where(mask, output_depths, -output_depths.max())
        xchange = np.zeros_like(test_depths)
        xchange[1:] = test_depths[1:] - test_depths[:-1]
        ychange = np.zeros_like(test_depths)
        ychange[:, 1:] = test_depths[:, 1:] - test_depths[:, :-1]
        rshade = 0.5 * (np.atan(xchange) + 1)
        #red_intensity = np.clip(image_mix1 * red_intensity + image_mix * normalized_img, 0, 1)
        gshade = (0.5 * (np.atan(ychange) + 1))
        #green_intensity = np.clip(image_mix1 * green_intensity + image_mix * normalized_img, 0, 1)  
        bshade = (0.5 * (np.atan(-xchange - ychange) + 1))
        #blue_intensity = np.clip(image_mix1 * blue_intensity + image_mix * normalized_img, 0, 1)
        #display_image = np.zeros(test_depths.shape + (3,), dtype=np.uint8)
        #display_image[:, :, 0] = (red_intensity * 255).astype(np.uint8)
        #display_image[:, :, 1] = (green_intensity * 255).astype(np.uint8)
        #display_image[:, :, 2] = (blue_intensity * 255).astype(np.uint8)
        output_plane = self.extruder.output_plane.astype(np.intp, copy=False)
        cplane = self.random_colors[output_plane] # colors in range 0..1
        mix = self.mix_slider.value
        mix1 = 1 - mix
        # compute channels in range 0..1, then combine and convert to uint8.
        #(type(imix1), type(nimg), type(imix), type(cplane), type(rshade))
        img_intensity = imix1 * nimg
        red_channel = imix * (mix * cplane[:,:,0] + mix1 * rshade) + img_intensity
        green_channel = imix * (mix * cplane[:,:,1] + mix1 * gshade) + img_intensity
        blue_channel = imix * (mix * cplane[:,:,2] + mix1 * bshade) + img_intensity
        rgb_image = np.stack([red_channel, green_channel, blue_channel], axis=-1)
        display_image = np.clip(rgb_image * 255, 0, 255).astype(np.uint8)
        self.image.change_array(display_image, scale=False)
        #self.info.text(
        #    f"X rotation: {rx:.2f} rad  Y rotation: {ry:.2f} rad  Z rotation: {rz:.2f} rad  Mix: {mix:.2f}"
        #)


if __name__ == "__main__":
    demo = ShadeDemo(input_labels, input_image, rescale=0.7)
    gz.serve(demo.dashboard().link())
