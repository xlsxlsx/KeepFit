"""Bounded downloads from the official public Nutrition5k bucket."""
import json
import urllib.parse
import urllib.request
from pathlib import Path
from .common import atomic_json,sha256

ROOT=Path('data/raw/nutrition5k-pilot')
BASE='https://storage.googleapis.com/nutrition5k_dataset/'


def fetch(url,path,limit=8_000_000):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return {'path':str(path),'sha256':sha256(path),'bytes':path.stat().st_size,'cached':True}
    req=urllib.request.Request(url,headers={'User-Agent':'KeepFit research pilot/1.0'})
    with urllib.request.urlopen(req,timeout=35) as r:
        payload=r.read(limit+1)
        if len(payload)>limit:raise ValueError('Download exceeds per-file bound')
    tmp=path.with_suffix(path.suffix+'.part');tmp.write_bytes(payload);tmp.replace(path)
    return {'url':url,'path':str(path),'sha256':sha256(path),'bytes':len(payload),'cached':False}


def probe():
    ROOT.mkdir(parents=True,exist_ok=True);results=[]
    tasks=[('bucket-rgbd-first.json','https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o?'+urllib.parse.urlencode({'prefix':'nutrition5k_dataset/imagery/realsense_overhead/','maxResults':5})),
        ('bucket-splits.json','https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o?'+urllib.parse.urlencode({'prefix':'nutrition5k_dataset/dish_ids/','maxResults':100})),
        ('dish_metadata_cafe1.csv',BASE+'nutrition5k_dataset/metadata/dish_metadata_cafe1.csv'),
        ('dish_metadata_cafe2.csv',BASE+'nutrition5k_dataset/metadata/dish_metadata_cafe2.csv'),
        ('ingredient_metadata.csv',BASE+'nutrition5k_dataset/metadata/ingredient_metadata.csv')]
    tasks.extend([('bucket-metadata.json','https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o?'+urllib.parse.urlencode({'prefix':'nutrition5k_dataset/metadata/','maxResults':100})),
        ('dish_ids_README.txt',BASE+'nutrition5k_dataset/dish_ids/README'),
        ('official_README.md','https://raw.githubusercontent.com/google-research-datasets/Nutrition5k/main/README.md')])
    tasks.extend((name,BASE+'nutrition5k_dataset/dish_ids/splits/'+name) for name in ('depth_train_ids.txt','depth_test_ids.txt','rgb_train_ids.txt','rgb_test_ids.txt'))
    for name,url in tasks:
        try:result=fetch(url,ROOT/name)
        except Exception as e:result={'url':url,'error':str(e)}
        results.append(result);print(json.dumps(result),flush=True)
    atomic_json(ROOT/'access.json',results)
    for name in ('bucket-rgbd-first.json','bucket-splits.json','bucket-metadata.json'):
        if (ROOT/name).exists():print(name,json.dumps([v['name'] for v in json.loads((ROOT/name).read_text())['items']]))


if __name__=='__main__':probe()
