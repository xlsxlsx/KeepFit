"""Generate food captions and visible-piece/container scores from a single RGB with local SmolVLM."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_patch_gallery import OUTPUT as ALIGNED
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-caption-evidence-v1')
FILES = Path('.cache/smolvlm-portion-256m')
DEPS = Path('.cache/smolvlm-portion-deps')
REVISION = 'd039ab0d4b9311b617e8ffec1d06c8464364aeb3'
WEIGHT_HASH = '74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e'
PROMPTS = (
    'What food do you see? Describe its name, shape and visible pieces in one short sentence.',
    'How many pieces of food can be seen? Choose one letter: A one intact item, B two or three pieces, C many separate pieces, D a heap or liquid with no distinct count. Answer with the letter only.',
    'Which container holds the food? Choose a letter: A no container, B a plate, C a bowl or cup, D a box or wrapper. Answer with the letter only.',
)


def setup():
    sys.path.append(str(DEPS.resolve()))
    from transformers import Idefics3ForConditionalGeneration, Idefics3Processor
    if sha256(FILES / 'model.safetensors') != WEIGHT_HASH:
        raise ValueError('The visual-language checkpoint failed verification.')
    proc = Idefics3Processor.from_pretrained(FILES, local_files_only=True, use_fast=True)
    proc.tokenizer.padding_side = 'left'
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {'longest_edge': 512}
    model = Idefics3ForConditionalGeneration.from_pretrained(FILES, local_files_only=True,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa').eval().cuda()
    return proc, model


def crop(frame):
    y, x = np.nonzero(frame.max(2) > 2)
    edge = int(np.ceil(max(np.ptp(x) + 1, np.ptp(y) + 1) * 1.16))
    left = (int(x.max()) + int(x.min()) + 1 - edge) // 2
    top = (int(y.max()) + int(y.min()) + 1 - edge) // 2
    return Image.fromarray(frame).crop((left, top, left + edge, top + edge))


@torch.inference_mode()
def infer(proc, model, frames):
    prompt_texts = [proc.apply_chat_template([{'role': 'user', 'content': [
                    {'type': 'image'}, {'type': 'text', 'text': msg}]}], add_generation_prompt=True) for msg in PROMPTS]
    inputs = proc(text=[prompt_texts[0]] * len(frames), images=[[crop(frame)] for frame in frames],
                  return_tensors='pt', padding=True).to('cuda')
    rgb = inputs.pop('pixel_values').to(torch.bfloat16)
    mask = inputs.pop('pixel_attention_mask')
    visual = model.model.get_image_features(rgb, mask)
    pred = model.generate(**inputs, image_hidden_states=visual, do_sample=False, num_beams=1,
                          max_new_tokens=24, use_cache=True)
    texts = proc.batch_decode(pred[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    vectors = []
    answers = []
    for msg in prompt_texts[1:]:
        # The same photo embedding is reused across prompts. The expanded placeholder must
        # have one image token per visual embedding, as it has in the caption prompt.
        expanded = msg.replace('<image>', '<fake_token_around_image><global-img>' +
                               '<image>' * proc.image_seq_len + '<fake_token_around_image>')
        tokens = proc.tokenizer([expanded] * len(frames), return_tensors='pt').to('cuda')
        if (tokens.input_ids == proc.image_token_id).sum(1).tolist() != [visual.shape[1]] * len(frames):
            raise ValueError('Incorrect image-token sequence for question.')
        result = model.model(**tokens, image_hidden_states=visual, use_cache=False)
        hidden = result.last_hidden_state[:, -1]
        logits = model.lm_head(hidden).float()
        letter_ids = []
        for word in 'ABCD':
            ids = [proc.tokenizer.encode(w, add_special_tokens=False) for w in (word, ' ' + word)]
            letter_ids.append(sorted({s[0] for s in ids if len(s) == 1}))
        scores = torch.stack([logits[:, ids].logsumexp(-1) for ids in letter_ids], -1)
        answers.append(scores.softmax(-1).cpu().numpy())
        vectors.append(hidden.float().cpu().numpy())
    return texts, np.concatenate(answers, -1), np.mean(vectors, 0)


def run(smoke, batch):
    data = Development.load(PREPARED)
    archive = ALIGNED / 'training-oof.npz'
    if sha256(archive) != read_json(ALIGNED / 'training-lock.json')['oof_sha256']:
        raise ValueError('Misaligned training forecast slots.')
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ids'], data.train)
        slots = saved['slots']
    key = np.r_[data.view_indices[data.train[:, None], slots].ravel(), data.view_indices[data.val].ravel()]
    if len(key) != len(set(key)) or len(key) != 2388:
        raise ValueError('Expected one sample per frozen evaluation RGB.')
    rgb = data.rgb_cache()
    proc, model = setup()
    if smoke:
        texts, scores, vectors = infer(proc, model, rgb[key[:2]])
        print('Captions', texts, 'scores', scores, 'latent', vectors.shape, flush=True)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    texts, responses, vectors = [], [], []
    for st in range(0, len(key), batch):
        block, a, b = infer(proc, model, rgb[key[st:st + batch]])
        texts.extend(block)
        responses.append(a)
        vectors.append(b)
        if (st // batch) % 15 == 0:
            print('VLM inference', st, '/', len(key), block[:1], flush=True)
    features = OUTPUT / 'single-photo-evidence.npz'
    np.savez_compressed(features, view_index=key, answers=np.concatenate(responses), hidden=np.concatenate(vectors))
    names = OUTPUT / 'captions.json'
    atomic_json(names, {'rgb_indices': key.tolist(), 'captions': texts})
    atomic_json(OUTPUT / 'feature-verification.json', {'weight_sha256': WEIGHT_HASH, 'model_revision': REVISION,
        'source_sha256': sha256(__file__), 'dataset': data.fingerprint, 'captions_sha256': sha256(names),
        'evidence_sha256': sha256(features), 'images': len(key), 'external_images_sent': 0, 'test_images': 0,
        'single_image': True, 'prompts': PROMPTS, 'model_files': {p.name: sha256(p) for p in FILES.glob('*')},
        'transformers_version': '4.57.6'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--batch', default=16, type=int)
    args = parser.parse_args()
    run(args.smoke, args.batch)
