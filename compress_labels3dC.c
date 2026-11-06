#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdint.h>

static int checked_add(npy_intp *accumulator, npy_intp amount)
{
    if (amount < 0 || *accumulator > NPY_MAX_INTP - amount) {
        return 0;
    }
    *accumulator += amount;
    return 1;
}

static PyObject *encode3dC(PyObject *self, PyObject *args)
{
    PyObject *volume_obj;
    if (!PyArg_ParseTuple(args, "O", &volume_obj)) {
        return NULL;
    }

    PyArrayObject *volume = (PyArrayObject *)PyArray_FROM_OTF(
        volume_obj, NPY_UINT16, NPY_ARRAY_CARRAY_RO);
    if (volume == NULL) {
        return NULL;
    }

    if (PyArray_NDIM(volume) != 3) {
        Py_DECREF(volume);
        PyErr_SetString(PyExc_ValueError, "volume must be a 3D uint16 array");
        return NULL;
    }

    const npy_intp dim0 = PyArray_DIM(volume, 0);
    const npy_intp dim1 = PyArray_DIM(volume, 1);
    const npy_intp dim2 = PyArray_DIM(volume, 2);
    if (dim0 > UINT16_MAX || dim1 > UINT16_MAX || dim2 > UINT16_MAX) {
        Py_DECREF(volume);
        PyErr_SetString(PyExc_ValueError, "volume shape dimensions must be <= 65535");
        return NULL;
    }

    const uint16_t *input = (const uint16_t *)PyArray_DATA(volume);
    npy_intp size = 3;

    for (npy_intp i = 0; i < dim0; ++i) {
        for (npy_intp j = 0; j < dim1; ++j) {
            const npy_intp row_base = (i * dim1 + j) * dim2;
            int has_nonzero = 0;
            for (npy_intp k = 0; k < dim2; ++k) {
                if (input[row_base + k] != 0) {
                    has_nonzero = 1;
                    break;
                }
            }
            if (!has_nonzero) {
                continue;
            }
            if (!checked_add(&size, 2)) {
                Py_DECREF(volume);
                PyErr_SetString(PyExc_OverflowError, "encoded array would be too large");
                return NULL;
            }
            npy_intp k = 0;
            while (k < dim2) {
                const uint16_t value = input[row_base + k];
                if (value == 0) {
                    ++k;
                    continue;
                }
                ++k;
                while (k < dim2 && input[row_base + k] == value) {
                    ++k;
                }
                if (!checked_add(&size, 3)) {
                    Py_DECREF(volume);
                    PyErr_SetString(PyExc_OverflowError, "encoded array would be too large");
                    return NULL;
                }
            }
            if (!checked_add(&size, 1)) {
                Py_DECREF(volume);
                PyErr_SetString(PyExc_OverflowError, "encoded array would be too large");
                return NULL;
            }
        }
    }

    npy_intp encoded_shape[1] = {size};
    PyArrayObject *encoded = (PyArrayObject *)PyArray_SimpleNew(1, encoded_shape, NPY_UINT16);
    if (encoded == NULL) {
        Py_DECREF(volume);
        return NULL;
    }
    uint16_t *output = (uint16_t *)PyArray_DATA(encoded);
    npy_intp out_index = 0;

    output[out_index++] = (uint16_t)dim0;
    output[out_index++] = (uint16_t)dim1;
    output[out_index++] = (uint16_t)dim2;

    for (npy_intp i = 0; i < dim0; ++i) {
        for (npy_intp j = 0; j < dim1; ++j) {
            const npy_intp row_base = (i * dim1 + j) * dim2;
            int has_nonzero = 0;
            for (npy_intp k = 0; k < dim2; ++k) {
                if (input[row_base + k] != 0) {
                    has_nonzero = 1;
                    break;
                }
            }
            if (!has_nonzero) {
                continue;
            }

            output[out_index++] = (uint16_t)i;
            output[out_index++] = (uint16_t)j;

            npy_intp k = 0;
            while (k < dim2) {
                const uint16_t value = input[row_base + k];
                if (value == 0) {
                    ++k;
                    continue;
                }
                const npy_intp start = k;
                ++k;
                while (k < dim2 && input[row_base + k] == value) {
                    ++k;
                }
                const npy_intp length = k - start;
                output[out_index++] = value;
                output[out_index++] = (uint16_t)start;
                output[out_index++] = (uint16_t)length;
            }
            output[out_index++] = 0;
        }
    }

    Py_DECREF(volume);

    if (out_index != size) {
        Py_DECREF(encoded);
        PyErr_SetString(PyExc_RuntimeError, "internal encoding size mismatch");
        return NULL;
    }

    return (PyObject *)encoded;
}

static PyObject *decode3dC(PyObject *self, PyObject *args)
{
    PyObject *encoded_obj;
    if (!PyArg_ParseTuple(args, "O", &encoded_obj)) {
        return NULL;
    }

    PyArrayObject *encoded = (PyArrayObject *)PyArray_FROM_OTF(
        encoded_obj, NPY_UINT16, NPY_ARRAY_CARRAY_RO);
    if (encoded == NULL) {
        return NULL;
    }

    if (PyArray_NDIM(encoded) != 1) {
        Py_DECREF(encoded);
        PyErr_SetString(PyExc_ValueError, "encoding must be a 1D uint16 array");
        return NULL;
    }

    const npy_intp encoded_length = PyArray_DIM(encoded, 0);
    if (encoded_length < 3) {
        Py_DECREF(encoded);
        PyErr_SetString(PyExc_ValueError, "encoding must include at least 3 shape values");
        return NULL;
    }

    const uint16_t *input = (const uint16_t *)PyArray_DATA(encoded);
    const npy_intp shape[3] = {(npy_intp)input[0], (npy_intp)input[1], (npy_intp)input[2]};
    const npy_intp dim0 = shape[0];
    const npy_intp dim1 = shape[1];
    const npy_intp dim2 = shape[2];

    PyArrayObject *volume = (PyArrayObject *)PyArray_ZEROS(3, (npy_intp *)shape, NPY_UINT16, 0);
    if (volume == NULL) {
        Py_DECREF(encoded);
        return NULL;
    }
    uint16_t *output = (uint16_t *)PyArray_DATA(volume);

    npy_intp index = 3;
    while (index < encoded_length) {
        if (index + 1 >= encoded_length) {
            Py_DECREF(encoded);
            Py_DECREF(volume);
            PyErr_SetString(PyExc_ValueError, "truncated encoding while reading row coordinates");
            return NULL;
        }

        const npy_intp i = (npy_intp)input[index++];
        const npy_intp j = (npy_intp)input[index++];
        if (i >= dim0 || j >= dim1) {
            Py_DECREF(encoded);
            Py_DECREF(volume);
            PyErr_SetString(PyExc_ValueError, "row coordinates are out of bounds");
            return NULL;
        }

        const npy_intp row_base = (i * dim1 + j) * dim2;
        while (1) {
            if (index >= encoded_length) {
                Py_DECREF(encoded);
                Py_DECREF(volume);
                PyErr_SetString(PyExc_ValueError, "unterminated run list in encoding");
                return NULL;
            }

            const uint16_t value = input[index++];
            if (value == 0) {
                break;
            }

            if (index + 1 >= encoded_length) {
                Py_DECREF(encoded);
                Py_DECREF(volume);
                PyErr_SetString(PyExc_ValueError, "truncated run in encoding");
                return NULL;
            }

            const npy_intp start = (npy_intp)input[index++];
            const npy_intp length = (npy_intp)input[index++];

            if (start > dim2 || length > dim2 || start + length > dim2) {
                Py_DECREF(encoded);
                Py_DECREF(volume);
                PyErr_SetString(PyExc_ValueError, "run extends beyond row bounds");
                return NULL;
            }

            for (npy_intp offset = 0; offset < length; ++offset) {
                output[row_base + start + offset] = value;
            }
        }
    }

    Py_DECREF(encoded);
    return (PyObject *)volume;
}

static PyMethodDef CompressLabelsMethods[] = {
    {"encode3dC", encode3dC, METH_VARARGS, "Run-length encode a 3D uint16 label volume."},
    {"decode3dC", decode3dC, METH_VARARGS, "Decode a run-length encoded uint16 label volume."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef compress_labels3dC_module = {
    PyModuleDef_HEAD_INIT,
    "compress_labels3dC",
    NULL,
    -1,
    CompressLabelsMethods
};

PyMODINIT_FUNC PyInit_compress_labels3dC(void)
{
    import_array();
    return PyModule_Create(&compress_labels3dC_module);
}
