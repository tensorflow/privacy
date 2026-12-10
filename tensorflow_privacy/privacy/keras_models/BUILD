load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_applicable_licenses = ["//third_party/py/tensorflow_privacy:license"],
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "keras_models",
    srcs = ["__init__.py"],
    type_checking = True,
)

py_library(
    name = "dp_keras_model",
    srcs = [
        "dp_keras_model.py",
    ],
    type_checking = True,
    deps = [
        "//tensorflow_privacy/privacy/fast_gradient_clipping:clip_grads",
        "//tensorflow_privacy/privacy/fast_gradient_clipping:common_manip_utils",
        "//tensorflow_privacy/privacy/fast_gradient_clipping:gradient_clipping_utils",
        "//tensorflow_privacy/privacy/fast_gradient_clipping:noise_utils",
        "//tensorflow_privacy/privacy/sparsity_preserving_noise:layer_registry",
        "//tensorflow_privacy/privacy/sparsity_preserving_noise:sparse_noise_utils",
    ],
)

py_test(
    name = "dp_keras_model_test",
    srcs = ["dp_keras_model_test.py"],
    shard_count = 16,
    type_checking = False,
    deps = [
        "//tensorflow_privacy/privacy/fast_gradient_clipping:layer_registry",
        "//tensorflow_privacy/privacy/keras_models:dp_keras_model",
    ],
)

py_test(
    name = "dp_keras_model_distributed_test",
    timeout = "long",
    srcs = ["dp_keras_model_distributed_test.py"],
    tags = [
        "manual",
    ],
    type_checking = False,
    deps = [
        ":dp_keras_model",
        "//tensorflow_privacy/privacy/fast_gradient_clipping:layer_registry",
    ],
)
