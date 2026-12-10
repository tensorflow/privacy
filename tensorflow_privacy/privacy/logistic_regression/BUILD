load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "logistic_regression",
    srcs = ["__init__.py"],
    type_checking = True,
)

py_library(
    name = "multinomial_logistic",
    srcs = ["multinomial_logistic.py"],
    type_checking = True,
    deps = [
        ":datasets",
        ":single_layer_softmax",
        "//tensorflow_privacy/privacy/optimizers:dp_optimizer_keras",
    ],
)

py_test(
    name = "multinomial_logistic_test",
    size = "large",
    srcs = ["multinomial_logistic_test.py"],
    local = True,
    type_checking = False,
    deps = [
        ":datasets",
        ":multinomial_logistic",
        "//tensorflow_privacy/privacy/analysis:compute_dp_sgd_privacy_lib",
    ],
)

py_library(
    name = "datasets",
    srcs = ["datasets.py"],
    type_checking = True,
)

py_test(
    name = "datasets_test",
    size = "small",
    srcs = ["datasets_test.py"],
    tags = ["requires-net:external"],
    type_checking = False,
    deps = [":datasets"],
)

py_library(
    name = "single_layer_softmax",
    srcs = ["single_layer_softmax.py"],
    type_checking = True,
    deps = [":datasets"],
)

py_test(
    name = "single_layer_softmax_test",
    size = "medium",
    srcs = ["single_layer_softmax_test.py"],
    shard_count = 4,
    type_checking = False,
    deps = [
        ":datasets",
        ":single_layer_softmax",
    ],
)
