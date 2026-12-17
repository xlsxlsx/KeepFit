"""Render a verified photo, the synthetic occluder, and the only accepted adjacent crop."""

import csv
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import ecustfd_controlled_occlusion as oc
from .common import read_json, sha256

OUT=Path('research/portionnet/ecustfd-adjacent-rescue-v1')
PHOTO='JPEGImages/mix008S(1).JPG'


def draw():
    with (OUT/'first-predictions.csv').open(encoding='utf8',newline='') as f:
        result=next(r for r in csv.DictReader(f) if r['photo']==PHOTO and r['condition']=='food40')
    assert result['baseline']=='tomato' and result['rescued']=='tomato|banana' and int(result['scored_proposals'])==1
    _,first,photos,_=oc.crop.source.load(fold_pool=True)
    intervention=read_json(oc.OUTPUT/'intervention.json')['photo_plan']
    record=next(p for p in intervention if p['photo']==PHOTO and p['condition']=='food40')
    original=Image.open(BytesIO(photos[PHOTO])).convert('RGB')
    img=np.array(original)
    left,top,right,bottom=record['rect']
    img[top:bottom,left:right]=oc.PAPER
    ok,check=cv2.imencode('.png',np.ascontiguousarray(img[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1])
    assert ok and oc.crop.source.release.git_hash(check.tobytes())==record['image_sha']
    order=[p for arm in oc.ARMS for p in intervention if p['condition']==arm]
    j=next(i for i,p in enumerate(order) if p==record)
    crops=OUT/'first'/'crop-features.npz'
    assert sha256(crops)==read_json(crops.with_name('crop-features.json'))['sha256']
    with np.load(crops) as z:
        keys=[k for k in z['keys'] if k.startswith(str(j)+':')]
    assert len(keys)==1
    mask=np.unpackbits(np.frombuffer(bytes.fromhex(keys[0].split(':')[1]),dtype='u1')).reshape(24,24)
    cover=cv2.resize(mask,original.size,interpolation=cv2.INTER_NEAREST)
    overlay=img.copy()
    overlay[cover>0]=(.76*img[cover>0]+.24*np.array([0,165,106])).astype('u1')
    contours,_=cv2.findContours(cover,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay,contours,-1,(8,118,71),3)
    width=360
    height=round(original.height*width/original.width)
    canvas=Image.new('RGB',(width*3+64,height+133),'white')
    pen=ImageDraw.Draw(canvas)
    def font(size,bold=False):
        return ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd.ttc' if bold else 'msyh.ttc'),size)
    panels=((original,'原图','香蕉和番茄','实测'),(Image.fromarray(img),'同一张图，加灰纸','只找到番茄','预测'),
             (Image.fromarray(overlay),'在纸边再找一次','绿色为补找香蕉的候选区','预测'))
    amounts=[float(result[k]) for k in ('actual_ml','baseline_ml','rescued_ml')]
    for i,((photo,title,detail,tag),v) in enumerate(zip(panels,amounts)):
        x=16+i*(width+16)
        pen.text((x,8),title,font=font(19,True),fill='#233341')
        canvas.paste(photo.resize((width,height),Image.Resampling.LANCZOS),(x,43))
        pen.text((x,height+52),f'{tag} {v:.0f} 毫升',font=font(23,True),fill='#164a39' if i==2 else '#233341')
        pen.text((x,height+92),detail,font=font(15),fill='#45525a')
    output=OUT/'banana-and-tomato-rescue.png'
    canvas.save(output,optimize=True)
    print(output,canvas.size)


if __name__=='__main__':
    draw()
