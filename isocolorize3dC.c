#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdint.h>

static int project_point(
    const double *m,
    double x,
    double y,
    double z,
    double *out_x,
    double *out_y,
    double *out_z)
{
    const double px = m[0] * x + m[1] * y + m[2] * z + m[3];
    const double py = m[4] * x + m[5] * y + m[6] * z + m[7];
    const double pz = m[8] * x + m[9] * y + m[10] * z + m[11];
    const double pw = m[12] * x + m[13] * y + m[14] * z + m[15];
    if (pw == 0.0) {
        return 0;
    }
    const double inv_w = 1.0 / pw;
    *out_x = px * inv_w;
    *out_y = py * inv_w;
    *out_z = pz * inv_w;
    return 1;
}

#define ISOCOLORIZE_KERNEL(TYPE, SUFFIX)                                             \
static void isocolorize_##SUFFIX(                                                    \
    const TYPE *input_volume,                                                        \
    uint8_t *output_matrix2d,                                                        \
    double *depth_matrix2d,                                                          \
    npy_intp input_dim0, npy_intp input_dim1, npy_intp input_dim2,                   \
    npy_intp output_dim0, npy_intp output_dim1,                                      \
    const double *view_matrix, double intensity)                                     \
{                                                                                     \
    for (npy_intp h = 0; h < output_dim0; h++) {                                     \
        for (npy_intp w = 0; w < output_dim1; w++) {                                 \
            depth_matrix2d[h * output_dim1 + w] = INFINITY;                          \
            uint8_t *pixel = &output_matrix2d[(h * output_dim1 + w) * 3];            \
            pixel[0] = 0;                                                             \
            pixel[1] = 0;                                                             \
            pixel[2] = 0;                                                             \
        }                                                                             \
    }                                                                                 \
                                                                                      \
    for (npy_intp i = 1; i < input_dim0 - 1; i++) {                                  \
        for (npy_intp j = 1; j < input_dim1 - 1; j++) {                              \
            for (npy_intp k = 1; k < input_dim2 - 1; k++) {                          \
                double neighborhood_min = 0.0;                                        \
                double neighborhood_max = 0.0;                                        \
                int first_value = 1;                                                  \
                for (npy_intp di = -1; di <= 1; di++) {                              \
                    for (npy_intp dj = -1; dj <= 1; dj++) {                          \
                        for (npy_intp dk = -1; dk <= 1; dk++) {                      \
                            const npy_intp idx =                                      \
                                ((i + di) * input_dim1 + (j + dj)) * input_dim2      \
                                + (k + dk);                                           \
                            const double v = (double)input_volume[idx];               \
                            if (first_value) {                                        \
                                neighborhood_min = v;                                 \
                                neighborhood_max = v;                                 \
                                first_value = 0;                                      \
                            } else {                                                  \
                                if (v < neighborhood_min) neighborhood_min = v;       \
                                if (v > neighborhood_max) neighborhood_max = v;       \
                            }                                                         \
                        }                                                             \
                    }                                                                 \
                }                                                                     \
                if (neighborhood_min > intensity || neighborhood_max < intensity) {   \
                    continue;                                                         \
                }                                                                     \
                                                                                      \
                const npy_intp x_plus = ((i + 1) * input_dim1 + j) * input_dim2 + k; \
                const npy_intp x_minus = ((i - 1) * input_dim1 + j) * input_dim2 + k;\
                const npy_intp y_plus = (i * input_dim1 + (j + 1)) * input_dim2 + k; \
                const npy_intp y_minus = (i * input_dim1 + (j - 1)) * input_dim2 + k;\
                const npy_intp z_plus = (i * input_dim1 + j) * input_dim2 + (k + 1); \
                const npy_intp z_minus = (i * input_dim1 + j) * input_dim2 + (k - 1);\
                double gx = ((double)input_volume[x_plus] - (double)input_volume[x_minus]) / 2.0; \
                double gy = ((double)input_volume[y_plus] - (double)input_volume[y_minus]) / 2.0; \
                double gz = ((double)input_volume[z_plus] - (double)input_volume[z_minus]) / 2.0; \
                const double norm = sqrt(gx * gx + gy * gy + gz * gz);               \
                if (norm > 0.0) {                                                     \
                    gx /= norm;                                                       \
                    gy /= norm;                                                       \
                    gz /= norm;                                                       \
                }                                                                     \
                                                                                      \
                const uint8_t color0 = (uint8_t)fmin(fmax((gx + 1.0) * 127.5, 0.0), 255.0); \
                const uint8_t color1 = (uint8_t)fmin(fmax((gy + 1.0) * 127.5, 0.0), 255.0); \
                const uint8_t color2 = (uint8_t)fmin(fmax((gz + 1.0) * 127.5, 0.0), 255.0); \
                                                                                      \
                double projected_h, projected_w, projected_z;                         \
                if (!project_point(                                                   \
                        view_matrix,                                                  \
                        (double)i, (double)j, (double)k,                              \
                        &projected_h, &projected_w, &projected_z)) {                  \
                    continue;                                                         \
                }                                                                     \
                const long pixel_h = (long)nearbyint(projected_h);                    \
                const long pixel_w = (long)nearbyint(projected_w);                    \
                if (pixel_h < 0 || pixel_h >= output_dim0                             \
                    || pixel_w < 0 || pixel_w >= output_dim1) {                       \
                    continue;                                                         \
                }                                                                     \
                                                                                      \
                double h_min = 0.0, h_max = 0.0, w_min = 0.0, w_max = 0.0;           \
                int first_corner = 1;                                                 \
                for (npy_intp di = 0; di <= 1; di++) {                                \
                    for (npy_intp dj = 0; dj <= 1; dj++) {                            \
                        for (npy_intp dk = 0; dk <= 1; dk++) {                        \
                            double corner_h, corner_w, corner_z;                       \
                            if (!project_point(                                       \
                                    view_matrix,                                      \
                                    (double)(i + di),                                 \
                                    (double)(j + dj),                                 \
                                    (double)(k + dk),                                 \
                                    &corner_h, &corner_w, &corner_z)) {               \
                                continue;                                             \
                            }                                                         \
                            if (first_corner) {                                       \
                                h_min = h_max = corner_h;                             \
                                w_min = w_max = corner_w;                             \
                                first_corner = 0;                                     \
                            } else {                                                  \
                                if (corner_h < h_min) h_min = corner_h;               \
                                if (corner_h > h_max) h_max = corner_h;               \
                                if (corner_w < w_min) w_min = corner_w;               \
                                if (corner_w > w_max) w_max = corner_w;               \
                            }                                                         \
                        }                                                             \
                    }                                                                 \
                }                                                                     \
                if (first_corner) {                                                   \
                    continue;                                                         \
                }                                                                     \
                                                                                      \
                const npy_intp h_start = (npy_intp)floor(h_min);                      \
                const npy_intp h_end = (npy_intp)ceil(h_max);                         \
                const npy_intp w_start = (npy_intp)floor(w_min);                      \
                const npy_intp w_end = (npy_intp)ceil(w_max);                         \
                                                                                      \
                for (npy_intp h = h_start; h <= h_end; h++) {                         \
                    if (h < 0 || h >= output_dim0) {                                  \
                        continue;                                                     \
                    }                                                                 \
                    for (npy_intp w = w_start; w <= w_end; w++) {                     \
                        if (w < 0 || w >= output_dim1) {                              \
                            continue;                                                 \
                        }                                                             \
                        const npy_intp depth_index = h * output_dim1 + w;             \
                        if (projected_z < depth_matrix2d[depth_index]) {               \
                            depth_matrix2d[depth_index] = projected_z;                \
                            uint8_t *out_pixel = &output_matrix2d[depth_index * 3];   \
                            out_pixel[0] = color0;                                    \
                            out_pixel[1] = color1;                                    \
                            out_pixel[2] = color2;                                    \
                        }                                                             \
                    }                                                                 \
                }                                                                     \
            }                                                                         \
        }                                                                             \
    }                                                                                 \
}

ISOCOLORIZE_KERNEL(double, double)
ISOCOLORIZE_KERNEL(float, float)
ISOCOLORIZE_KERNEL(uint8_t, uint8)
ISOCOLORIZE_KERNEL(uint16_t, uint16)
ISOCOLORIZE_KERNEL(int16_t, int16)
ISOCOLORIZE_KERNEL(int32_t, int32)

static PyObject *isocolorize3C(PyObject *self, PyObject *args)
{
    PyObject *output_obj;
    PyObject *depth_obj;
    PyObject *input_obj;
    PyObject *matrix_obj;
    double intensity;

    if (!PyArg_ParseTuple(
            args, "OOOOd",
            &output_obj, &depth_obj, &input_obj, &matrix_obj, &intensity)) {
        return NULL;
    }

    if (!PyArray_Check(output_obj) || !PyArray_Check(depth_obj)
        || !PyArray_Check(input_obj) || !PyArray_Check(matrix_obj)) {
        PyErr_SetString(
            PyExc_TypeError,
            "output_matrix2d, depth_matrix2d, input_volume, and view_matrix must be numpy arrays");
        return NULL;
    }

    PyArrayObject *output = (PyArrayObject *)output_obj;
    PyArrayObject *depth = (PyArrayObject *)depth_obj;
    PyArrayObject *input = (PyArrayObject *)input_obj;
    PyArrayObject *matrix = (PyArrayObject *)matrix_obj;

    if (PyArray_NDIM(output) != 3 || PyArray_DIM(output, 2) != 3) {
        PyErr_SetString(PyExc_ValueError, "output_matrix2d must be a 3D array with shape (H, W, 3)");
        return NULL;
    }
    if (PyArray_NDIM(depth) != 2) {
        PyErr_SetString(PyExc_ValueError, "depth_matrix2d must be a 2D array");
        return NULL;
    }
    if (PyArray_NDIM(input) != 3) {
        PyErr_SetString(PyExc_ValueError, "input_volume must be a 3D array");
        return NULL;
    }
    if (PyArray_NDIM(matrix) != 2
        || PyArray_DIM(matrix, 0) != 4
        || PyArray_DIM(matrix, 1) != 4) {
        PyErr_SetString(PyExc_ValueError, "view_matrix must be a 4x4 array");
        return NULL;
    }
    if (PyArray_DIM(output, 0) != PyArray_DIM(depth, 0)
        || PyArray_DIM(output, 1) != PyArray_DIM(depth, 1)) {
        PyErr_SetString(
            PyExc_ValueError,
            "output_matrix2d and depth_matrix2d must share the same first two dimensions");
        return NULL;
    }

    if (!PyArray_CHKFLAGS(output, NPY_ARRAY_C_CONTIGUOUS)
        || !PyArray_CHKFLAGS(depth, NPY_ARRAY_C_CONTIGUOUS)
        || !PyArray_CHKFLAGS(input, NPY_ARRAY_C_CONTIGUOUS)
        || !PyArray_CHKFLAGS(matrix, NPY_ARRAY_C_CONTIGUOUS)) {
        PyErr_SetString(
            PyExc_ValueError,
            "output_matrix2d, depth_matrix2d, input_volume, and view_matrix must be C-contiguous");
        return NULL;
    }

    if (PyArray_TYPE(output) != NPY_UINT8) {
        PyErr_SetString(PyExc_TypeError, "output_matrix2d dtype must be uint8");
        return NULL;
    }
    if (PyArray_TYPE(depth) != NPY_FLOAT64) {
        PyErr_SetString(PyExc_TypeError, "depth_matrix2d dtype must be float64");
        return NULL;
    }
    if (PyArray_TYPE(matrix) != NPY_FLOAT64) {
        PyErr_SetString(PyExc_TypeError, "view_matrix dtype must be float64");
        return NULL;
    }

    const int dtype = PyArray_TYPE(input);
    if (dtype != NPY_FLOAT64 && dtype != NPY_FLOAT32
        && dtype != NPY_UINT8 && dtype != NPY_UINT16
        && dtype != NPY_INT16 && dtype != NPY_INT32) {
        PyErr_SetString(
            PyExc_TypeError,
            "unsupported input_volume dtype: supported dtypes are uint8, uint16, int16, int32, float32, float64");
        return NULL;
    }

    const npy_intp input_dim0 = PyArray_DIM(input, 0);
    const npy_intp input_dim1 = PyArray_DIM(input, 1);
    const npy_intp input_dim2 = PyArray_DIM(input, 2);
    const npy_intp output_dim0 = PyArray_DIM(output, 0);
    const npy_intp output_dim1 = PyArray_DIM(output, 1);
    const double *view_matrix = (const double *)PyArray_DATA(matrix);
    uint8_t *output_data = (uint8_t *)PyArray_DATA(output);
    double *depth_data = (double *)PyArray_DATA(depth);

    Py_BEGIN_ALLOW_THREADS
    switch (dtype) {
        case NPY_FLOAT64:
            isocolorize_double(
                (const double *)PyArray_DATA(input),
                output_data,
                depth_data,
                input_dim0, input_dim1, input_dim2,
                output_dim0, output_dim1,
                view_matrix, intensity);
            break;
        case NPY_FLOAT32:
            isocolorize_float(
                (const float *)PyArray_DATA(input),
                output_data,
                depth_data,
                input_dim0, input_dim1, input_dim2,
                output_dim0, output_dim1,
                view_matrix, intensity);
            break;
        case NPY_UINT8:
            isocolorize_uint8(
                (const uint8_t *)PyArray_DATA(input),
                output_data,
                depth_data,
                input_dim0, input_dim1, input_dim2,
                output_dim0, output_dim1,
                view_matrix, intensity);
            break;
        case NPY_UINT16:
            isocolorize_uint16(
                (const uint16_t *)PyArray_DATA(input),
                output_data,
                depth_data,
                input_dim0, input_dim1, input_dim2,
                output_dim0, output_dim1,
                view_matrix, intensity);
            break;
        case NPY_INT16:
            isocolorize_int16(
                (const int16_t *)PyArray_DATA(input),
                output_data,
                depth_data,
                input_dim0, input_dim1, input_dim2,
                output_dim0, output_dim1,
                view_matrix, intensity);
            break;
        case NPY_INT32:
            isocolorize_int32(
                (const int32_t *)PyArray_DATA(input),
                output_data,
                depth_data,
                input_dim0, input_dim1, input_dim2,
                output_dim0, output_dim1,
                view_matrix, intensity);
            break;
    }
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

static PyMethodDef IsocolorizeMethods[] = {
    {"isocolorize3C", isocolorize3C, METH_VARARGS,
     "Isocolorize a 3D volume into a 2D RGB image."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef isocolorize3dCmodule = {
    PyModuleDef_HEAD_INIT,
    "isocolorize3dC",
    NULL,
    -1,
    IsocolorizeMethods
};

PyMODINIT_FUNC PyInit_isocolorize3dC(void)
{
    import_array();
    return PyModule_Create(&isocolorize3dCmodule);
}
