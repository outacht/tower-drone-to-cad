"""Figure of the 3D result: points, 2D plan and 3D plan. Writes figures/plan_example.html, to print as PDF from a browser."""
import csv,math,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; D=str(ROOT/'runs/d2-tower-3d-plan')+'/'; OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
it=[{k:(v if k in('id','cls') else float(v)) for k,v in r.items()} for r in csv.DictReader(open(D+'equipment.csv'))]
ax=np.array([0.00511044,-0.3276319]); z0=10.267787488515236; BAD={r['id'] for r in csv.DictReader(open(D+'review.csv'))}
COL=dict(antenna='#1f5fbf',mw='#d97a00',rru='#7b3fa0')
z=np.load(D+'model_metres.npz'); X=z['xyz'].astype(float)-[*ax,z0]; rgb=z['rgb']
rad=np.hypot(X[:,0],X[:,1]); near=(rad<2.3)
LO,HI=24.8,34.1; S=19.5; H=(HI-LO)*S; T=20            # pt per metre
# pole profile, same rule as the notebook
prof=[]; rr=np.hypot(X[:,0],X[:,1])
for h in np.arange(20,HI,1.0):
    v=rr[(rr<.6)&(X[:,2]>=h)&(X[:,2]<h+1)]
    if len(v)>=15: prof.append((h+.5,float(np.median(v))))
top=max(o['z']+o['height']/2 for o in it)-z0; prof=[p for p in prof if p[0]<top]+[(top,prof[-1][1])]
prof=[(LO,float(np.interp(LO,*zip(*prof))))]+[p for p in prof if p[0]>LO]
o=[]; Y=lambda h:T+(HI-h)*S
def text(x,y,s,sz=7,a='middle',extra=''): o.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{sz}" text-anchor="{a}" {extra}>{s}</text>')
def line(x1,y1,x2,y2,c='#555',w=.4,extra=''): o.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{w}" {extra}/>')
def poly(p,f,c,w=.7,extra=''): o.append(f'<polygon points="{" ".join(f"{a:.2f},{b:.2f}" for a,b in p)}" fill="{f}" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" {extra}/>')
dash=lambda i:'stroke-dasharray="2 1.3"' if i['id'] in BAD else ''
def rect2(i,u):  # projected half width as in the notebook
    a=math.radians(90-i['azimuth']); f=abs(math.cos(a)*u[0]+math.sin(a)*u[1]); return (i['depth']*f+i['width']*math.sqrt(max(0,1-f*f)))/2
def axis(x):
    for h in range(26,35,2):
        if h<HI: line(x-2,Y(h),x,Y(h),'#222',.5); text(x-4,Y(h)+2.3,h,7,'end')
    line(x,Y(LO),x,Y(HI),'#222',.5)
# (a) points
cx=72; o.append('<g>')
sel=np.flatnonzero(near&(X[:,2]>LO)&(X[:,2]<HI)); rng=np.random.default_rng(0); sel=rng.permutation(sel)[:9000]; sel=sel[np.argsort(-X[sel,1])]
for k in sel:
    c=(rgb[k]*.8).astype(int); o.append(f'<rect x="{cx+X[k,0]*S-.3:.1f}" y="{Y(X[k,2])-.3:.1f}" width=".7" height=".7" fill="rgb({c[0]},{c[1]},{c[2]})"/>')
o.append('</g>'); axis(24); text(8,Y((LO+HI)/2),'Height above ground (m)',7.5,'middle',f'transform="rotate(-90 8 {Y((LO+HI)/2):.1f})"')
# (b) front view with labels at the sides
cx=196
for s in(-1,1): o.append('<polyline fill="none" stroke="#777" stroke-width=".7" points="'+' '.join(f'{cx+s*r*S:.2f},{Y(h):.2f}' for h,r in prof)+'"/>')
L=[];R=[]
for i in sorted(it,key=lambda i:-i['y']):
    u=(i['x']-ax[0])*S; w=rect2(i,(1,0))*S; h=i['z']-z0
    poly([(cx+u-w,Y(h+i['height']/2)),(cx+u+w,Y(h+i['height']/2)),(cx+u+w,Y(h-i['height']/2)),(cx+u-w,Y(h-i['height']/2))],COL[i['cls']],COL[i['cls']],.8,'fill-opacity=".10" '+dash(i))
    off=.36*i['height']*(1 if i['id'] in('A4','A8','A6','A9') else -1 if i['cls']=='antenna' and h<31 else 0)
    (L if u<-.13*S else R).append([Y(h+off),cx+u+(-w if u<-.13*S else w),i])
for side,q in((-1,L),(1,R)):
    q.sort(key=lambda t:t[0]); y=[t[0] for t in q]; g=8.2
    for _ in range(400):
        for k in range(len(y)-1):
            d=g-(y[k+1]-y[k])
            if d>0: y[k]-=d/2; y[k+1]+=d/2
        y[-1]=min(y[-1],Y(LO)-1); y[0]=max(y[0],T+4)
    xl=cx+side*46
    for (yy,xx,i),yt in zip(q,y): line(xx,yy,xl,yt,COL[i['cls']],.35); text(xl+side*1.5,yt+2.3,i['id'],6.5,'start' if side>0 else 'end',f'fill="{COL[i["cls"]]}"')
axis(130)
# (c) top view
cx,cy,s=326,T+72,24
for r in(prof[0][1],): o.append(f'<circle cx="{cx}" cy="{cy}" r="{r*s:.2f}" fill="none" stroke="#777" stroke-width=".7"/>')
for i in sorted(it,key=lambda i:i['z']):
    a=math.radians(90-i['azimuth']); f=np.array([math.cos(a),math.sin(a)])*i['depth']/2; r=np.array([-math.sin(a),math.cos(a)])*i['width']/2; m=np.array([i['x'],i['y']])-ax
    poly([(cx+(m+p*f+q*r)[0]*s,cy-(m+p*f+q*r)[1]*s) for p,q in((-1,-1),(1,-1),(1,1),(-1,1))],COL[i['cls']],COL[i['cls']],.8,'fill-opacity=".10" '+dash(i))
    if i['cls']=='antenna' and i['z']-z0<31:
        n=m/np.hypot(*m); e=.42; text(cx+(m+n*e)[0]*s,cy-(m+n*e)[1]*s+2.3,i['id'],6.5,'middle',f'fill="{COL[i["cls"]]}"')
nx,ny=cx+52,T+22; line(nx,ny,nx,ny-14,'#222',.7); poly([(nx-2,ny-13),(nx+2,ny-13),(nx,ny-18)],'#222','#222',.2); text(nx,ny+8,'N',7)
sx,sy=cx-s/2,cy+60; line(sx,sy,sx+s,sy,'#222',.9); [line(q,sy-2,q,sy+2,'#222',.6) for q in(sx,sx+s)]; text(sx+s/2,sy+9,'1 m',7)
ly=sy+20
for k,(n,c) in enumerate((('Antenna',COL['antenna']),('Microwave antenna',COL['mw']),('RRU',COL['rru']),('Error found on photos','#333'))):
    y=ly+k*9.6; poly([(cx-48,y-5),(cx-38,y-5),(cx-38,y+1),(cx-48,y+1)],c if k<3 else 'none',c,.8,'fill-opacity=".10" '+('stroke-dasharray="2 1.3"' if k==3 else '')); text(cx-34,y+.6,n,7,'start')
# (d) 3D, orthographic
cx=452; az,el=math.radians(-62),math.radians(14); S3=17.6
fw=np.array([math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)]); rt=np.array([-math.sin(az),math.cos(az),0]); up=np.cross(fw,rt)
mid=(LO+HI)/2; pr=lambda p:(cx+p@rt*S3,Y(mid)-(p-[0,0,mid])@up*S3)
F=[]; sh=np.array([.35,-.75,.55]); sh/=np.linalg.norm(sh)
def add(q,c,extra='',edge=None):
    q=np.array(q); n=np.cross(q[1]-q[0],q[2]-q[0]); n/=np.linalg.norm(n)+1e-9
    if n@fw<0: n=-n
    l=.62+.38*max(0,n@sh); b=[int(int(c[k:k+2],16)*l+255*(1-l)*0) for k in(1,3,5)]; F.append((q.mean(0)@fw,[pr(p) for p in q],f'rgb({b[0]},{b[1]},{b[2]})',edge,extra))
t=np.linspace(0,2*math.pi,33)
for (h1,r1),(h2,r2) in zip(prof,prof[1:]):
    for a,b in zip(t,t[1:]): add([(r1*math.cos(a),r1*math.sin(a),h1),(r1*math.cos(b),r1*math.sin(b),h1),(r2*math.cos(b),r2*math.sin(b),h2),(r2*math.cos(a),r2*math.sin(a),h2)],'#c8c8c8')
LT=dict(antenna='#8db4ea',mw='#f5b860',rru='#c39be0')
for i in it:
    a=math.radians(90-i['azimuth']); f=np.array([math.cos(a),math.sin(a),0])*i['depth']/2; r=np.array([-math.sin(a),math.cos(a),0])*i['width']/2; m=np.array([i['x']-ax[0],i['y']-ax[1],i['z']-z0]); v=np.array([0,0,i['height']/2])
    c={(p,q,k):m+p*f+q*r+k*v for p in(-1,1) for q in(-1,1) for k in(-1,1)}; Q=[(-1,-1),(-1,1),(1,1),(1,-1)]
    for ax_ in range(3):
        for sg in(-1,1):
            g=[c[tuple(np.insert(w,ax_,sg))] for w in Q]; n=[f,r,v][ax_]*sg
            if n@fw>0: add(g,LT[i['cls']],dash(i),COL[i['cls']])
for d,q,c,e,x in sorted(F,key=lambda k:k[0]): poly(q,c,e or c,.6 if e else .3,x)
for x,n in((72,'(a)'),(196,'(b)'),(326,'(c)'),(452,'(d)')): text(x,Y(LO)+17,n,8.5)
for x,n in((72,'3D points'),(196,'2D plan, front view'),(326,'2D plan, top view'),(452,'3D plan')): text(x,9,n,8)
W,Hh=516,int(Y(LO)+22)
open(OUT/'plan_example.html','w').write(f'<!doctype html><meta charset=utf-8><style>@page{{size:{W}pt {Hh}pt;margin:0}}html,body{{margin:0}}svg{{display:block;width:{W}pt;height:{Hh-.5}pt}}</style><svg viewBox="0 0 {W} {Hh-.5}" font-family="Times New Roman,Tinos,serif" fill="#111">{"".join(o)}</svg>')
print(W,Hh,'points',len(sel),'prof',prof)
