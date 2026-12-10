load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "v1",
    srcs = ["__init__.py"],
    type_checking = True,
)

py_library(
    name = "head",
    srcs = [
        "head.py",
    ],
    type_checking = True,
)

py_library(
    name = "dnn",
    srcs = [
        "dnn.py",
    ],
    type_checking = True,
    deps = [":head"],
)

py_library(
    name = "linear",
    srcs = [
        "linear.py",
    ],
    type_checking = True,
    deps = [":head"],
)

py_test(
    name = "head_test",
    timeout = "long",
    srcs = ["head_test.py"],
    type_checking = False,
    deps = [
        ":head",
        "//tensorflow_privacy/privacy/estimators:test_utils",
        "//tensorflow_privacy/privacy/optimizers:dp_optimizer",
    ],
)

py_test(
    name = "dnn_test",
    timeout = "long",
    srcs = ["dnn_test.py"],
    type_checking = False,
    deps = [
        ":dnn",
        "//tensorflow_privacy/privacy/estimators:test_utils",
        "//tensorflow_privacy/privacy/optimizers:dp_optimizer",
    ],
)

py_test(
    name = "linear_test",
    timeout = "long",
    srcs = ["linear_test.py"],
    type_checking = False,
    deps = [
        ":linear",
        "//tensorflow_privacy/privacy/estimators:test_utils",
        "//tensorflow_privacy/privacy/optimizers:dp_optimizer",
    ],
)
