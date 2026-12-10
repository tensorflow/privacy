load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "__init__",  # There is already a membership_inference_attack.
    srcs = ["__init__.py"],
    type_checking = True,
)

py_library(
    name = "plotting",
    srcs = ["plotting.py"],
    type_checking = True,
)

py_test(
    name = "membership_inference_attack_test",
    timeout = "long",
    srcs = ["membership_inference_attack_test.py"],
    type_checking = False,
    deps = [
        ":membership_inference_attack",
        "//tensorflow_privacy/privacy/privacy_tests:epsilon_lower_bound",
    ],
)

py_test(
    name = "data_structures_test",
    timeout = "long",
    srcs = ["data_structures_test.py"],
    type_checking = False,
    deps = [
        ":membership_inference_attack",
        "//tensorflow_privacy/privacy/privacy_tests:epsilon_lower_bound",
        "//tensorflow_privacy/privacy/privacy_tests:utils",
    ],
)

py_test(
    name = "dataset_slicing_test",
    srcs = ["dataset_slicing_test.py"],
    type_checking = False,
    deps = [":membership_inference_attack"],
)

py_test(
    name = "models_test",
    timeout = "long",
    srcs = ["models_test.py"],
    type_checking = False,
    deps = [":membership_inference_attack"],
)

py_test(
    name = "privacy_report_test",
    timeout = "long",
    srcs = ["privacy_report_test.py"],
    type_checking = False,
    deps = [
        ":membership_inference_attack",
        ":privacy_report",
        "//tensorflow_privacy/privacy/privacy_tests:epsilon_lower_bound",
    ],
)

py_library(
    name = "privacy_report",
    srcs = ["privacy_report.py"],
    type_checking = True,
    deps = [":membership_inference_attack"],
)

py_library(
    name = "membership_inference_attack",
    srcs = [
        "data_structures.py",
        "dataset_slicing.py",
        "membership_inference_attack.py",
        "models.py",
        "plotting.py",
        "seq2seq_mia.py",
    ],
    type_checking = True,
    deps = [
        "//tensorflow_privacy/privacy/privacy_tests:epsilon_lower_bound",
        "//tensorflow_privacy/privacy/privacy_tests:utils",
        "//third_party/py/joblib",
    ],
)

py_library(
    name = "utils_tensorboard",
    srcs = ["utils_tensorboard.py"],
    type_checking = True,
    deps = [":membership_inference_attack"],
)

py_test(
    name = "tf_estimator_evaluation_test",
    srcs = ["tf_estimator_evaluation_test.py"],
    type_checking = False,
    deps = [
        ":membership_inference_attack",
        ":tf_estimator_evaluation",
    ],
)

py_library(
    name = "tf_estimator_evaluation",
    srcs = ["tf_estimator_evaluation.py"],
    type_checking = True,
    deps = [
        ":membership_inference_attack",
        ":utils_tensorboard",
        "//tensorflow_privacy/privacy/privacy_tests:utils",
    ],
)

py_binary(
    name = "tf_estimator_evaluation_example",
    srcs = ["tf_estimator_evaluation_example.py"],
    type_checking = True,
    deps = [
        ":membership_inference_attack",
        ":tf_estimator_evaluation",
    ],
)

py_library(
    name = "keras_evaluation",
    srcs = ["keras_evaluation.py"],
    type_checking = True,
    deps = [
        ":membership_inference_attack",
        ":utils_tensorboard",
        "//tensorflow_privacy/privacy/privacy_tests:utils",
    ],
)

py_test(
    name = "seq2seq_mia_test",
    srcs = ["seq2seq_mia_test.py"],
    type_checking = False,
    deps = [":membership_inference_attack"],
)

py_binary(
    name = "keras_evaluation_example",
    srcs = ["keras_evaluation_example.py"],
    type_checking = True,
    deps = [
        ":keras_evaluation",
        ":membership_inference_attack",
    ],
)

py_test(
    name = "keras_evaluation_test",
    srcs = ["keras_evaluation_test.py"],
    type_checking = False,
    deps = [
        ":keras_evaluation",
        ":membership_inference_attack",
    ],
)

py_library(
    name = "advanced_mia",
    srcs = [
        "advanced_mia.py",
    ],
    type_checking = True,
    deps = ["//tensorflow_privacy/privacy/privacy_tests:utils"],
)

py_test(
    name = "advanced_mia_test",
    timeout = "long",
    srcs = ["advanced_mia_test.py"],
    type_checking = False,
    deps = [":advanced_mia"],
)

py_binary(
    name = "advanced_mia_example",
    srcs = ["advanced_mia_example.py"],
    type_checking = True,
    deps = [
        ":advanced_mia",
        ":membership_inference_attack",
        "//tensorflow_privacy/privacy/privacy_tests:utils",
    ],
)
