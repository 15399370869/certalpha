import pytest

from certalpha.pku_run_binding import run_binding, verify_resume, verify_alpha_selection


def test_resume_is_bound_to_data_code_protocol_parameters_and_alpha(tmp_path):
    code = tmp_path / "code.py"
    protocol = tmp_path / "protocol.json"
    alpha = tmp_path / "alpha.json"
    for path in (code, protocol, alpha):
        path.write_text(path.name)
    config = {"seed": 42}

    def binding():
        return run_binding(tmp_path, data_hash="a" * 64, protocol=protocol,
                           code_files=["code.py"], configuration=config, alpha_file=alpha)

    original = binding()
    entry = {"runtime_binding_sha256": original}
    verify_resume([entry], lambda _: binding())
    for path in (code, protocol, alpha):
        old = path.read_text()
        path.write_text(old + "changed")
        with pytest.raises(RuntimeError, match="新的实验目录"):
            verify_resume([entry], lambda _: binding())
        path.write_text(old)
    config["seed"] = 43
    with pytest.raises(RuntimeError, match="新的实验目录"):
        verify_resume([entry], lambda _: binding())
    with pytest.raises(RuntimeError, match="新的实验目录"):
        verify_resume([{}], lambda _: original)


def test_binding_rejects_missing_code_and_invalid_data_hash(tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}")
    with pytest.raises(ValueError):
        run_binding(tmp_path, data_hash="", protocol=protocol, code_files=[], configuration={})
    with pytest.raises(FileNotFoundError):
        run_binding(tmp_path, data_hash="a" * 64, protocol=protocol,
                    code_files=["missing.py"], configuration={})


def test_alpha_selection_requires_current_data_code_and_protocol():
    good = {"data_manifest_sha256": "data", "selection_code_sha256": "code",
            "label_protocol": "v1.2", "selection_binding_sha256": "binding"}
    verify_alpha_selection(good, data_hash="data", selection_code_hash="code", label_protocol="v1.2", selection_binding="binding")
    for key in good:
        wrong = dict(good)
        wrong[key] = "old"
        with pytest.raises(RuntimeError, match="重新选择"):
            verify_alpha_selection(wrong, data_hash="data", selection_code_hash="code", label_protocol="v1.2", selection_binding="binding")
