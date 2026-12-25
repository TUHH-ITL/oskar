import pytest

import yaml

from oskar_detection.detector import MODELS_DIR, load_spec, resolve_model
from oskar_detection.segmenter import SEGMENTER_ARCHITECTURES, load_segmenter_spec


def test_every_model_file_parses():
    files = sorted(MODELS_DIR.glob("*.yaml"))
    assert files
    for path in files:
        if yaml.safe_load(path.read_text())["architecture"] in SEGMENTER_ARCHITECTURES:
            assert load_segmenter_spec(path).class_label
            continue
        spec = load_spec(path)
        assert spec.class_label
        if spec.architecture == "yolo_seg":
            assert spec.engine.name.endswith(".plan") and len(spec.input_size) == 2
        else:
            assert spec.config.name.endswith(".yaml")


def test_bare_name_resolves_and_maskrcnn_config_defaults_next_to_weights():
    spec = load_spec("flowers_maskrcnn_sim")
    assert spec.architecture == "maskrcnn"
    assert spec.config == spec.weights.parent / "detectron2_config.yaml"


def test_unknown_model_is_an_error():
    with pytest.raises(FileNotFoundError):
        resolve_model("no_such_model")


def test_unknown_architecture_is_an_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("class_label: x\narchitecture: yolo\nweights: /nowhere.pth\n")
    with pytest.raises(ValueError):
        load_spec(bad)
