"""Install an evaluated local model without modifying meal records."""
import argparse
import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path


def install(source, user_data, python_path):
    source, user_data, python_path = source.resolve(), user_data.resolve(), python_path.resolve()
    if not python_path.is_file():
        raise ValueError('Inference Python executable is missing.')
    import onnx
    onnx.checker.check_model(str(source / 'model.onnx'))
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    evaluation = json.loads((source / 'evaluation.json').read_text(encoding='utf-8'))
    if not evaluation.get('test') or evaluation.get('onnx_max_absolute_difference') is None:
        raise ValueError('Test evaluation and ONNX parity report are required.')
    names_path = Path(__file__).with_name('label_names_zh.json')
    translations = json.loads(names_path.read_text(encoding='utf-8'))
    manifest['display_labels'] = {name: translations.get(name, name) for name in manifest['labels']}
    manifest['source'] = 'CAFSD; CC BY 4.0; https://github.com/IS2AI/Central_Asian_Food_Scenes_Dataset'
    manifest['training_scope'] = 'single-food bounding-box crops; not evaluated on whole meal photos'
    manifest['model_sha256'] = hashlib.sha256((source / 'model.onnx').read_bytes()).hexdigest()
    (source / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    user_data.mkdir(parents=True, exist_ok=True)
    target = user_data / 'models'
    stage = user_data / ('models.pending-' + uuid.uuid4().hex)
    if not target.resolve().is_relative_to(user_data) or not stage.resolve().is_relative_to(user_data):
        raise ValueError('Model paths must stay in the specified user-data directory.')
    stage.mkdir()
    for name in ('model.onnx', 'manifest.json', 'evaluation.json'):
        shutil.copy2(source / name, stage / name)
    (stage / 'ATTRIBUTION.txt').write_text('CAFSD: Karabay, Varol, Chan (2025). Dataset card: CC BY 4.0.\nhttps://github.com/IS2AI/Central_Asian_Food_Scenes_Dataset\nChanges: 20 common classes, single-food crops, duplicate-group exclusion, MobileNetV3-Small fine-tuning.\nBase weights: torchvision MobileNetV3-Small ImageNet-1K, mobilenet_v3_small-047dcff4.pth.\nThis model does not predict portion weights or nutritional content.\n', encoding='utf-8')
    previous = None
    if target.exists():
        previous = user_data / ('models.previous-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6])
        if not previous.resolve().is_relative_to(user_data):
            raise ValueError('Backup path escapes user data.')
        target.rename(previous)
    try:
        stage.rename(target)
    except Exception:
        if previous is not None:
            previous.rename(target)
        raise
    runtime_temp = user_data / ('runtime.' + uuid.uuid4().hex + '.tmp')
    config = {}
    if (user_data / 'runtime.json').exists():
        config = json.loads((user_data / 'runtime.json').read_text(encoding='utf-8'))
        shutil.copy2(user_data / 'runtime.json', user_data / ('runtime.before-model-install-' + uuid.uuid4().hex[:8] + '.json'))
    config['pythonPath'] = str(python_path)
    runtime_temp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(runtime_temp, user_data / 'runtime.json')
    print(json.dumps({'installed': str(target), 'python': str(python_path), 'version': manifest['version'], 'classes': len(manifest['labels']), 'model_sha256': manifest['model_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--user-data', type=Path, required=True)
    p.add_argument('--python', type=Path, required=True)
    args = p.parse_args()
    install(args.model_dir, args.user_data, args.python)
