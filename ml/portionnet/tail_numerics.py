"""Audit tail re-execution numerical changes without training or test inputs."""
import os
from pathlib import Path
import json
import numpy as np
import torch
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights
from .common import atomic_json,seed_everything
from .compare_frozen_students import load_backbones
from .generalization_controls import SmallHeadNet,budget_batches
from .partial_finetune import configure,encode_tail,PARENT


def run():
    root=Path('models/portionnet/runs/mfp3d-partial-finetune-v1');torch.set_num_threads(8);seed_everything(7)
    device=torch.device('cuda');data=json.loads((PARENT/'dataset-split42.json').read_text())
    assert all(r['source']=='train' for r in data['rows'])
    ref=torch.from_numpy(np.load(PARENT/'development-rgb-features.npy')).to(device)
    prefix=torch.from_numpy(np.load(root/'development-resnet-layer3.npy')).to(device)
    model=SmallHeadNet(92);load_backbones(model,{'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
        'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)});model.to(device);configure(model,False)
    ids=[i for i,r in enumerate(data['rows']) if r['split']=='train'];records=[]
    for deterministic in (False,True):
        torch.backends.cudnn.deterministic=deterministic
        for batch in (list(range(16)),budget_batches(ids,316,7)[0],budget_batches(ids,316,7)[-1]):
            configure(model,False);a=encode_tail(model,ref[batch,:768],prefix[batch])
            configure(model,True);b=encode_tail(model,ref[batch,:768],prefix[batch])
            difference=(a-ref[batch]).abs()
            records.append({'deterministic_cudnn':deterministic,'batch_indices':batch,
                'max_abs_feature_difference_to_fixed_cache':float(difference.max()),
                'mean_abs_feature_difference_to_fixed_cache':float(difference.mean()),
                'frozen_vs_unfrozen_forward_max_abs':float((a-b.detach()).abs().max())})
    atomic_json(root/'tail-numerics.json',{'status':'completed','test_evaluations':0,'records':records,
        'interpretation':'Tail re-execution may differ numerically from one-time full-backbone caching. Compare matched re-execution arms, not historical frozen trajectories.'})
    print(json.dumps(records))


if __name__=='__main__':
    os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run()
