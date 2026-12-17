"""Draw the published mix010 side photograph and replay both model outputs."""

import csv
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import ecustfd_mixed_inputs as data
from . import ecustfd_two_food_sum as pieces
from . import ecustfd_whole_object_masks as whole
from .common import read_json, sha256


PHOTO = 'JPEGImages/mix010S(1).JPG'
SCENE = 'mix010'
SETUP = 'per-dish-exclusion'
COLORS = {'apple': '#855ac2', 'lemon': '#21877a', 'tomato': '#235ba1'}
NAMES = {'apple': '苹果', 'tomato': '番茄', 'lemon': '柠檬'}


def prediction(folder, expected_digest):
    path = folder / (SETUP + '-predictions.csv')
    assert sha256(path) == expected_digest
    with path.open(encoding='utf-8', newline='') as stream:
        return next(row for row in csv.DictReader(stream) if row['photo'] == PHOTO)


def evidence():
    rows, held, pixels, _ = data.load(fold_pool=True)
    old = read_json(pieces.OUTPUT/'results.json')['setups'][SETUP]
    study = read_json(whole.OUTPUT/'results.json')
    new = study['setups'][SETUP]
    old_record = prediction(pieces.OUTPUT, old['ledger'])
    new_record = prediction(whole.OUTPUT, new['ledger'])
    regions = read_json(pieces.OUTPUT/(SETUP+'-regions.json'))
    detections = next(r['detections'] for r in regions if r['path']==PHOTO)
    assert [c for _,c,_ in detections] == old_record['detected'].split('|')
    parent_rule = next(r for r in old['protocols'] if SCENE in r['scenes'])
    mask_rule = next(r for r in new['locks'] if SCENE in r['scenes'])
    names = [r['path'] for r in rows+held]
    index = names.index(PHOTO)
    features = pieces.OUTPUT/'features'
    assert sha256(features/'patches.npz') == read_json(features/'features.json')['sha256']
    with np.load(features/'patches.npz') as cache:
        np.testing.assert_array_equal(cache['paths'], names)
        x = pieces.unit(cache['patches'].astype('f4'))
        stats = pieces.training_stats(x[:len(rows)], cache['boxes'][:len(rows)])
    fit = whole.eligible(rows, set(parent_rule['fit_ids']))
    model = pieces.fit_detector(stats, rows, fit)
    score = pieces.score_map(x[index], model)
    mask_path = whole.OUTPUT/'rgb-proposals.json'
    assert sha256(mask_path) == study['mask_cache']
    masks = read_json(mask_path)
    assert masks['plan']['names'][index] == PHOTO
    assert masks['plan']['blobs'][index] == data.release.git_hash(pixels[PHOTO])
    candidates = whole.candidates(whole.unpack(masks['masks'][index]), score, model[0])
    accepted = whole.choose(candidates, mask_rule['rule'])
    old_labels = [c for _,c,_ in detections]
    new_labels = [c for c,_ in accepted]
    assert new_labels == new_record['detected'].split('|')
    old_amount = sum(model[-1][c][0] for c in old_labels)
    new_amount = sum(model[-1][c][0] for c in new_labels)
    truth = sum(r['volume_ml'] for r in held[index-len(rows)]['items'])
    assert old_amount == float(old_record['automatic-sum_ml']) == 900
    assert new_amount == float(new_record['intact-sum_ml']) == truth == 280
    photo = Image.open(BytesIO(pixels[PHOTO])).convert('RGB')
    return photo, detections, accepted, (truth,old_amount,new_amount)


def draw():
    photo, boxes, masks, amounts = evidence()
    width = 475
    height = round(width*photo.height/photo.width)
    gutter, margin = 20, 34
    left = [margin + i*(width+gutter) for i in range(3)]
    y = 160
    canvas = Image.new('RGB', (left[-1]+width+margin, y+height+124), '#ffffff')
    ink = ImageDraw.Draw(canvas)
    fonts = Path('C:/Windows/Fonts')
    def label(x, y, text, size, color='#173346', bold=False):
        face = ImageFont.truetype(str(fonts/('msyhbd.ttc' if bold else 'msyh.ttc')),size)
        ink.text((x,y),text,font=face,fill=color,anchor='lt')

    label(margin,28,'一盘柠檬和番茄，为什么会多算两个苹果？',39,bold=True)
    label(margin,86,'同一张侧拍照片　·　每种方法各自估一次',23,color='#516577')
    titles = ('原始照片', '先认小块，再相加', '先圈出整个食物，再相加')
    for x,title in zip(left,titles):
        label(x,y-39,title,25,bold=True)
        canvas.paste(photo.resize((width,height), Image.Resampling.LANCZOS),(x,y))
    for _,category,box in boxes:
        x0,y0,x1,y1 = np.rint(np.array(box)*[width,height,width,height]).astype(int)
        ink.rectangle((left[1]+x0,y+y0,left[1]+x1,y+y1),outline=COLORS[category],width=4)
    for category,flat_mask in masks:
        mask_img=Image.fromarray(flat_mask.reshape(pieces.GRID,pieces.GRID).astype('u1')*255)
        scaled=mask_img.resize((width,height),Image.Resampling.NEAREST)
        colored=Image.new('RGB',(width,height),COLORS[category])
        canvas.paste(colored,(left[2],y),scaled.point(lambda v: round(.31*v)))
        outlines,_=cv2.findContours(np.asarray(scaled),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for outline in outlines:
            line=[(left[2]+int(a),y+int(b)) for a,b in outline[:,0]]
            ink.line(line+line[:1],fill=COLORS[category],width=4)
    for i,amount in enumerate(amounts):
        label(left[i],y+height+17,('实测' if i==0 else '预测')+f' {amount:.0f} 毫升',29,bold=True)
    foot=y+height+69
    label(left[0],foot,'实物有 2 样',22,color='#516577')
    for position, names in ((1,[category for _,category,_ in boxes]),(2,[category for category,_ in masks])):
        x=left[position]
        for name in dict.fromkeys(names):
            ink.rectangle((x,foot+4,x+15,foot+19),fill=COLORS[name])
            label(x+24,foot,NAMES[name]+f' ×{names.count(name)}',21)
            x+=119
    path = whole.OUTPUT/'mix010-side-comparison.png'
    canvas.save(path,optimize=True)
    print(path,canvas.size)


if __name__ == '__main__':
    draw()
