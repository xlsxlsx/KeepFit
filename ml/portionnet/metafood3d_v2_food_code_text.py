"""Encode all locally available USDA food descriptions independently of the portion dataset."""

import json
import unicodedata
from zipfile import ZipFile

import numpy as np
import torch

from . import metafood3d_v2_seed7_clip_text as clip
from . import metafood3d_v2_seed7_usda_portions as usda
from .common import atomic_json,sha256


OUTPUT = clip.OUTPUT.parent/'portionnet-open-recipe-gallery-v1'


@torch.inference_mode()
def run():
    with ZipFile(usda.USDA) as archive:
        foods=json.loads(archive.read('surveyDownload.json'))['SurveyFoods']
    records=[]
    for food in foods:
        kcal=[float(i['amount']) for i in food.get('foodNutrients',[]) if i['nutrient']['id']==1008 and i['amount']>0]
        if not kcal:
            continue
        description=unicodedata.normalize('NFKD',food['description']).encode('ascii','ignore').decode().strip()
        records.append((str(food['foodCode']),description,kcal[0]/100))
    codes,names,densities=zip(*sorted(records),strict=True)
    if len(set(codes))!=len(codes):
        raise ValueError('The USDA catalogue has duplicate codes.')
    prompts=['a photo of '+name.replace('NFS','unspecified').lower()+'.' for name in names]
    tokens=clip.tokenize(prompts)
    if sha256(clip.WEIGHTS)!=clip.PUBLIC_SHA:
        raise ValueError('Text weights changed.')
    net=torch.jit.load(str(clip.WEIGHTS),map_location='cuda').eval()
    encoded=torch.cat([net.encode_text(group.cuda()).float().cpu() for group in tokens.split(64)])
    encoded=torch.nn.functional.normalize(encoded,dim=1).numpy()
    if encoded.shape!=(len(codes),512) or not np.isfinite(encoded).all():
        raise ValueError('Invalid description embeddings.')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    path=OUTPUT/'catalogue.npz'
    np.savez_compressed(path,codes=codes,descriptions=names,kcal_g=np.array(densities),text=encoded)
    atomic_json(OUTPUT/'catalogue.json',{'items':len(codes),'source_foods':len(foods),'archive_sha256':sha256(usda.USDA),
        'model':clip.PUBLIC_SHA,'bpe':clip.VOCAB_SHA,'source_sha256':sha256(__file__),'sha256':sha256(path),
        'portion_labels_used':0})
    print('Encoded USDA descriptions with usable kcal/g',len(codes),flush=True)


if __name__=='__main__':
    run()
