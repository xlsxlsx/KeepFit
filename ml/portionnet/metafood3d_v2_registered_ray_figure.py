"""Plot one held RGB, its scan-hull depth and its single-photo estimate on common scales."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import Normalize

from . import metafood3d_v2_registered_ray_maps as maps
from .common import read_json,sha256
from .metafood3d_v2_under30 import Development,PREPARED


def run():
    data=Development.load(PREPARED)
    folder=maps.OUTPUT
    evidence=folder/'single-photo-profiles.npz'
    if sha256(evidence)!=read_json(folder/'results.json')['predicted_profiles_sha256']:
        raise ValueError('Prediction grid changed.')
    with np.load(evidence) as z:
        np.testing.assert_array_equal(z['ids'],data.val)
        predicted=z['relative_span']
    source=folder/'dev-maps.npz'
    if sha256(source)!=read_json(folder/'maps.json')['files']['dev']:
        raise ValueError('Reference geometry changed.')
    with np.load(source) as z:
        targets=z['targets'][:,:,0]
    rgb=data.rgb_cache()
    fp=FontProperties(fname=str(Path('C:/Windows/Fonts/msyh.ttc')))
    items=[('Apple','苹果'),('Doughnut','甜甜圈'),('Pancake','薄饼')]
    fig,axes=plt.subplots(3,3,figsize=(7.4,5.55),layout='constrained')
    for i,(key,label) in enumerate(items):
        j=next(j for j,k in enumerate(data.val) if data.objects[k]['class_name']==key)
        slot=13
        original=rgb[data.view_indices[data.val[j],slot]]
        y,x=np.nonzero(original.max(-1)>2)
        crop=original[y.min():y.max()+1,x.min():x.max()+1]
        height,width=crop.shape[:2]
        extent=(0,width,height,0)
        for ax in axes[i]:
            ax.set_facecolor('#161623')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[i,0].imshow(crop,extent=extent)
        axes[i,0].set_ylabel(label,fontproperties=fp,fontsize=13)
        for ax,table in zip(axes[i,1:],(targets[j,slot],predicted[j,slot]),strict=True):
            im=ax.imshow(table,extent=extent,norm=Normalize(0,1),cmap='magma',interpolation='nearest')
    for ax,title in zip(axes[0],('原图','扫描外壳的厚薄','单张照片猜的厚薄'),strict=True):
        ax.set_title(title,fontproperties=fp,fontsize=13,pad=8)
    fig.suptitle('同一份食物，哪里厚，哪里薄？',fontproperties=fp,fontsize=16)
    cb=fig.colorbar(im,ax=list(axes[:,-1]),fraction=.055,pad=.05,ticks=[0,.5,1])
    cb.ax.set_yticklabels(['薄','中间','厚'],fontproperties=fp)
    fig.savefig(folder/'thickness-profiles.png',dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    run()
