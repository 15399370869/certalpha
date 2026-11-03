import hashlib
import json
import pytest
from certalpha.isolated_replay_worker import container_command


@pytest.mark.parametrize('image',['sha256:'+'a'*64,'python@sha256:'+'b'*64])
def test_immutable_image_id_or_registry_digest(tmp_path,image):
    bundle=tmp_path/'bundle';bundle.mkdir()
    content=b'print(1)';(bundle/'worker.py').write_bytes(content)
    (bundle/'manifest.json').write_text(json.dumps({'files':{'worker.py':hashlib.sha256(content).hexdigest()}}))
    command=container_command(bundle,tmp_path/'out',image=image,entrypoint='worker.py')
    assert image in command and '--pull=never' in command and '--network=none' in command


@pytest.mark.parametrize('image',['python:latest','sha256:abc','python@sha256:'+'a'*63])
def test_mutable_or_incomplete_image_ref_rejected(tmp_path,image):
    with pytest.raises(ValueError,match='digest'):
        container_command(tmp_path/'bundle',tmp_path/'out',image=image,entrypoint='worker.py')
