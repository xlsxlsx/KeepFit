"""Identify perfectly flat or replicated digital padding before looking for compressed edges."""

import numpy as np
from . import nutrition5k_zoom_restore as previous


def recognized_box(rgb):
    h,w=rgb.shape[:2]
    if min(w,h)<16:
        return 0,0,w,h

    def symmetric(box):
        x0,y0,x1,y1=box
        gaps=np.asarray([x0/w,y0/h,(w-x1)/w,(h-y1)/h])
        return (gaps.min()>=.035 and gaps.max()<=.315 and
                abs(x0-(w-x1))<=2 and abs(y0-(h-y1))<=2 and
                abs((x0+w-x1)/w-(y0+h-y1)/h)<=.035)

    # A solid strip has the exact same RGB triplet at every location.
    diff=np.any(rgb!=rgb[0,0],axis=2)
    ys=np.flatnonzero(diff.any(axis=1))
    xs=np.flatnonzero(diff.any(axis=0))
    if len(xs) and len(ys):
        box=(int(xs[0]),int(ys[0]),int(xs[-1])+1,int(ys[-1])+1)
        if symmetric(box):
            return box

    # With edge extension, the last repeated row and column belong to the valid photograph.
    dx=np.flatnonzero(np.any(rgb[:,1:]!=rgb[:,:-1],axis=(0,2)))
    dy=np.flatnonzero(np.any(rgb[1:]!=rgb[:-1],axis=(1,2)))
    if len(dx) and len(dy):
        box=(int(dx[0]),int(dy[0]),int(dx[-1])+2,int(dy[-1])+2)
        if symmetric(box):
            return box
    return previous.recognized_box(rgb)
