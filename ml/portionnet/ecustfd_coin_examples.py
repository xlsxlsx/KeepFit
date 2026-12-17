"""Illustrate the frozen single-image estimator with two mooncakes and its largest plum miss."""

import csv
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import prepare_ecustfd_portions as release
from .common import read_json, sha256

OUT=Path('research/portionnet/ecustfd-external-coin-size-v1')
RAW=Path('data/raw/ecustfd-resized-author-v1/remaining-single-specimens')


def draw():
    assert read_json(OUT/'results.json')['ledger']==sha256(OUT/'predictions.csv')
    with (OUT/'predictions.csv').open(encoding='utf8',newline='') as stream:
        predictions={r['id']:r for r in csv.DictReader(stream)}
    _, files=release.author_release(release.AUDIT)
    font_root=Path('C:/Windows/Fonts')
    normal=ImageFont.truetype(str(font_root/'msyh.ttc'),21)
    bold=ImageFont.truetype(str(font_root/'msyhbd.ttc'),23)
    canvas=Image.new('RGB',(1072,423),'white')
    pen=ImageDraw.Draw(canvas)
    panels=[('mooncake005','小月饼'),('mooncake006','大月饼'),('plum004','李子')]
    for i,(ident,name) in enumerate(panels):
        r=predictions[ident]
        blob=(RAW/r['photo']).read_bytes()
        assert release.git_hash(blob)==files[r['photo']]['sha']
        with Image.open(BytesIO(blob)) as source:
            pic=ImageOps.contain(source.convert('RGB'),(336,248),Image.Resampling.LANCZOS)
        x=16+352*i
        pen.text((x,9),name,font=bold,fill='#233341')
        canvas.paste(pic,(x+(336-pic.width)//2,47+(248-pic.height)//2))
        for line,(caption,key) in enumerate([('实测','true_ml'),('原来猜','parent_ml'),('用硬币猜','all-type-ruler_ml')]):
            amount=int(round(float(r[key])))
            pen.text((x,302+36*line),f'{caption}　{amount} 毫升',font=bold if line==0 else normal,
                     fill='#233341' if line!=2 else '#185447')
    canvas.save(OUT/'mooncakes-and-plum.png',optimize=True)


if __name__=='__main__':
    draw()
