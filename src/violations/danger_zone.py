"""Boundary-inclusive point-in-polygon for illustrative zones."""
from math import isfinite

def in_polygon(point, polygon, eps=1e-9):
    x,y=map(float,point);vertices=[tuple(map(float,v)) for v in polygon]
    if len(vertices)<3 or not all(isfinite(z) for p in [point,*vertices] for z in p):
        raise ValueError("Invalid polygon or point")
    inside=False
    for (ax,ay),(bx,by) in zip(vertices,vertices[1:]+vertices[:1]):
        dx,dy=bx-ax,by-ay
        cross=(x-ax)*dy-(y-ay)*dx
        if abs(cross)<=eps and min(ax,bx)-eps<=x<=max(ax,bx)+eps and min(ay,by)-eps<=y<=max(ay,by)+eps:
            return True
        if (ay>y)!=(by>y):
            intercept=ax+(y-ay)*(bx-ax)/(by-ay)
            if x<intercept:inside=not inside
    return inside
