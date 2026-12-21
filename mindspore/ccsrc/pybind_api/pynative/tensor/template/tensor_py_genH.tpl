/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TENSOR_PY_GEN_H
#define TENSOR_PY_GEN_H

#include "pybind_api/pynative/tensor/tensor_api/auto_generate/tensor_api.h"
#include "pybind11/pybind11.h"
#include "pybind_api/pynative/tensor/tensor_register/tensor_func_reg.h"

namespace py = pybind11;
namespace mindspore {
namespace tensor {

static inline PyObject *CallTensorMethod(PyObject *self, PyObject *args, PyObject *kwargs,
                                         PyObject *(*method)(PyObject *, PyObject *, PyObject *),
                                         bool return_self) {
  PyObject *result = nullptr;
  try {
    result = method(self, args, kwargs);
    if (result == nullptr || !return_self) {
      return result;
    }
    if (result == self) {
      return result;
    }
    if (!IsTensorPy(result) || !IsTensorPy(self)) {
      return result;
    }
    auto *self_py = reinterpret_cast<PyType<TensorPy> *>(self);
    auto *result_py = reinterpret_cast<PyType<TensorPy> *>(result);
    if (result_py->value.has_stub()) {
      // In-place pyboost methods dispatch asynchronously and their output aliases
      // self. Preserve identity without waiting on the result future.
      Py_DECREF(result);
      Py_INCREF(self);
      return self;
    }
    auto self_tensor = self_py->value.GetTensor();
    auto result_tensor = result_py->value.GetTensor();
    if (self_tensor == nullptr || result_tensor == nullptr || self_tensor != result_tensor) {
      // In-place kernels must return the input Tensor object itself. A different
      // Tensor here means the operation did not write back to self (for example a
      // functional fallback), so do not silently replace the result with self.
      return result;
    }
    Py_DECREF(result);
    Py_INCREF(self);
    return self;
  } catch (py::error_already_set &e) {
    Py_XDECREF(result);
    e.restore();
    return NULL;
  } catch (const std::runtime_error &e) {
    Py_XDECREF(result);
    if (dynamic_cast<const py::index_error *>(&e)) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } else if (dynamic_cast<const py::value_error *>(&e)) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } else if (dynamic_cast<const py::type_error *>(&e)) {
      PyErr_SetString(PyExc_TypeError, e.what());
    } else {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return NULL;
  } catch (...) {
    Py_XDECREF(result);
    PyErr_SetString(PyExc_RuntimeError, "Unknown Error!");
    return NULL;
  }
}

#define DEFINE_TENSOR_METHOD_CPYWRAPPER(NAME)                                                          \
  static PyObject *TensorMethod##NAME##_CPyWrapper(PyObject *self, PyObject *args, PyObject *kwargs) { \
    return CallTensorMethod(self, args, kwargs, TensorMethod##NAME, false);                            \
  }

#define DEFINE_TENSOR_METHOD_CPYWRAPPER_INPLACE(NAME)                                                  \
  static PyObject *TensorMethod##NAME##_CPyWrapper(PyObject *self, PyObject *args, PyObject *kwargs) { \
    return CallTensorMethod(self, args, kwargs, TensorMethod##NAME, true);                             \
  }


#define DEFINE_TENSOR_METHODS_CPYWRAPPERS()         \
${CPyWrapper_defs}

extern PyMethodDef *TensorMethods;
}  // namespace tensor
}  // namespace mindspore
#endif  // TENSOR_PY_GEN_H
