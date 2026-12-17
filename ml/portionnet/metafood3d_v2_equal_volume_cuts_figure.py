"""Show projected cut locations together with independently measured shares."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from . import metafood3d_v2_equal_volume_cuts as cuts
from .common import read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


def run():
    data = Development.load(PREPARED)
    archive = cuts.OUTPUT/'independent-cut-check.npz'
    if sha256(archive)!=read_json(cuts.OUTPUT/'results.json')['archive_sha256']:
        raise ValueError('Regional verification changed.')
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    fig, axes = plt.subplots(2,2,figsize=(7.5,5.1),layout='constrained')
    rgb = data.rgb_cache()
    slot = 13
    with np.load(archive) as evidence:
        methods = evidence['methods'].tolist()
        for row,(name,title) in enumerate((('Mango','芒果'),('Waffle','华夫饼'))):
            index = next(j for j,i in enumerate(data.val) if data.objects[i]['class_name']==name)
            frame = rgb[data.view_indices[data.val[index],slot]]
            bounds = evidence['rgb_bbox_edges'][index,slot]
            (left,right),(top,bottom) = bounds
            image = frame[top:bottom,left:right]
            height,width = image.shape[:2]
            for ax,method in zip(axes[row],('visible_area','thickness'),strict=True):
                m = methods.index(method)
                boundaries = evidence['rgb_cut_fractions'][index,slot,0,m,[1,3,5]] * width
                fractions = evidence['scan_fractions'][:,index,slot,0,m].mean(0).reshape(4,2).sum(1)
                ax.imshow(image,extent=(0,width,height,0))
                for x in boundaries:
                    ax.axvline(x,color='black',linewidth=2.3)
                    ax.axvline(x,color='#c7ff73',linewidth=1.35)
                ax.set_xlabel('    '.join(f'{value:.0%}' for value in fractions),fontsize=11,labelpad=3)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            axes[row,0].set_ylabel(title,fontproperties=font,fontsize=13)
    axes[0,0].set_title('按照片面积画线',fontproperties=font,fontsize=14)
    axes[0,1].set_title('按预测厚度画线',fontproperties=font,fontsize=14)
    fig.suptitle('希望每块占 25%：从左到右，扫描测得各占多少？',fontproperties=font,fontsize=15)
    fig.savefig(cuts.OUTPUT/'four-pieces.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    run()
