load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "optimizers",
    srcs = ["__init__.py"],
    type_checking = True,
)

py_library(
    name = "clip_and_aggregate_gradients",
    srcs = [
        "clip_and_aggregate_gradients.py",
    ],
    type_checking = True,
)

py_library(
    name = "dp_optimizer",
    srcs = [
        "dp_optimizer.py",
    ],
    type_checking = True,
    deps = ["//tensorflow_privacy/privacy/dp_query:gaussian_query"],
)

py_library(
    name = "dp_optimizer_factory",
    srcs = [
        "dp_optimizer_keras.py",
    ],
    type_checking = True,
    deps = [
        "//tensorflow_privacy/privacy/dp_query",
        "//tensorflow_privacy/privacy/dp_query:gaussian_query",
        "//tensorflow_privacy/privacy/dp_query:restart_query",
        "//tensorflow_privacy/privacy/dp_query:tree_aggregation_query",
    ],
)

py_library(
    name = "dp_optimizer_keras_sparse",
    srcs = [
        "dp_optimizer_keras_sparse.py",
    ],
    type_checking = True,
    deps = [":clip_and_aggregate_gradients"],
)

py_library(
    name = "dp_optimizer_vectorized",
    srcs = [
        "dp_optimizer_vectorized.py",
    ],
    type_checking = True,
)

py_library(
    name = "dp_optimizer_keras",
    srcs = [
        "dp_optimizer_keras.py",
    ],
    type_checking = True,
    deps = [
        "//tensorflow_privacy/privacy/dp_query",
        "//tensorflow_privacy/privacy/dp_query:gaussian_query",
        "//tensorflow_privacy/privacy/dp_query:restart_query",
        "//tensorflow_privacy/privacy/dp_query:tree_aggregation_query",
    ],
)

py_library(
    name = "dp_optimizer_keras_vectorized",
    srcs = [
        "dp_optimizer_keras_vectorized.py",
    ],
    type_checking = True,
    deps = ["//tensorflow_privacy/privacy/dp_query:gaussian_query"],
)

py_test(
    name = "clip_and_aggregate_gradients_test",
    srcs = ["clip_and_aggregate_gradients_test.py"],
    type_checking = False,
    deps = [":clip_and_aggregate_gradients"],
)

py_test(
    name = "dp_optimizer_test",
    timeout = "long",
    srcs = ["dp_optimizer_test.py"],
    type_checking = False,
    deps = [
        ":dp_optimizer",
        "//tensorflow_privacy/privacy/dp_query:gaussian_query",
    ],
)

py_test(
    name = "dp_optimizer_keras_sparse_test",
    timeout = "long",
    srcs = ["dp_optimizer_keras_sparse_test.py"],
    type_checking = False,
    deps = [":dp_optimizer_keras_sparse"],
)

py_test(
    name = "dp_optimizer_keras_sparse_distributed_test",
    timeout = "long",
    srcs = ["dp_optimizer_keras_sparse_distributed_test.py"],
    tags = [
        "manual",
    ],
    type_checking = False,
    deps = [":dp_optimizer_keras_sparse"],
)

py_test(
    name = "dp_optimizer_vectorized_test",
    timeout = "long",
    srcs = ["dp_optimizer_vectorized_test.py"],
    type_checking = False,
    deps = [":dp_optimizer_vectorized"],
)

py_test(
    name = "dp_optimizer_eager_test",
    timeout = "long",
    srcs = ["dp_optimizer_eager_test.py"],
    type_checking = False,
    deps = [
        ":dp_optimizer",
        "//tensorflow_privacy/privacy/dp_query:gaussian_query",
    ],
)

py_test(
    name = "dp_optimizer_keras_test",
    timeout = "long",
    srcs = ["dp_optimizer_keras_test.py"],
    type_checking = False,
    deps = [
        ":dp_optimizer_keras",
        ":dp_optimizer_keras_vectorized",
    ],
)
