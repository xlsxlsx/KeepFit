"""Display the two actual camera views and the frozen per-photo volume estimates."""

import csv
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import prepare_ecustfd_portions as release
from .common import read_json, sha256

OUT=Path('research/portionnet/ecustfd-opposite-view-readout-v1')
RAW=Path('data/raw/ecustfd-resized-author-v1')


def run():
    results=read_json(OUT/'results.json')
    assert sha256(OUT/'predictions.csv')==results['ledger']
    protocol=read_json(OUT/'protocol.json')
    spec={v['path']:v for v in protocol['views']}
    with (OUT/'predictions.csv').open(encoding='utf8',newline='') as stream:
        rows={(r['id'],r['view']):r for r in csv.DictReader(stream)}
    fonts=Path('C:/Windows/Fonts')
    caption=ImageFont.truetype(str(fonts/'msyh.ttc'),20)
    heading=ImageFont.truetype(str(fonts/'msyhbd.ttc'),23)
    canvas=Image.new('RGB',(1006,610),'white')
    pen=ImageDraw.Draw(canvas)
    items=[('mooncake006','大月饼'),('plum004','李子'),('sachima003','沙琪玛')]
    for i,(ident,label) in enumerate(items):
        x=14+i*332
        truth=float(rows[ident,'T']['true_ml'])
        assert truth==float(rows[ident,'S']['true_ml'])
        pen.text((x,9),f'{label}　实测 {truth:.0f} 毫升',font=heading,fill='#283847')
        for j,(view,name) in enumerate([('T','俯拍'),('S','侧拍')]):
            r=rows[ident,view]
            loc={'initial':'remaining-single-specimens','opposite':'opposite-single-views'}[r['which']]
            blob=(RAW/loc/r['photo']).read_bytes()
            assert release.git_hash(blob)==spec[r['photo']]['jpeg_git_blob']
            with Image.open(BytesIO(blob)) as im:
                pic=ImageOps.contain(im.convert('RGB'),(316,226),Image.Resampling.LANCZOS)
            y=52+274*j
            canvas.paste(pic,(x+(316-pic.width)//2,y+(226-pic.height)//2))
            guess=float(r['joint'])
            pen.text((x,y+229),f'{name}猜 {guess:.0f} 毫升',font=caption,fill='#185447')
    canvas.save(OUT/'top-and-side.png',optimize=True)


if __name__=='__main__':
    run()
