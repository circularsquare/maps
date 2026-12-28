# The ten pairs on 4-china as the game's riders have them: each zone pair's own weekend tilt (market.rs set_tourism, day_weight), both ends' packs open; beside the scripts' place-level tilt and the panel's flat factor. argv: tree trainworld. Reads only.
import os,sys,json,math,numpy as np
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; T=sys.argv[1]; sys.path.insert(0,T+'/pipeline'); import longtrip_fit as LF
S='C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7600/'; L=lambda p:json.load(open(S+p,encoding='utf8'))
reg=json.load(open(T+'/app/src/game/registry.json',encoding='utf8')); m=LF.Market(rows=json.load(open(T+'/app/src/game/market-rows.json',encoding='utf8')),rule=reg['market']['rule']); m.tour(0); A=m._att; F,TT,_=LF.tour_constants()
tr=lambda v,p: np.clip(np.log(np.maximum(v,1e-9)/np.maximum(p,1)/F)/math.log(TT/F),0,1)*(v>0)
R=m.rule; ten=['nyc-mim','nyc-orl','nyc-tap','nyc-cic','nyc-lsn']; ids=sorted({z for p in ten for z in p.split('-')})
P={z:json.load(open(f'{T}/data/packs/{z}.market.json',encoding='utf8')) for z in ids}; Z={}
sites={z:np.array([r[:5] for r in P[z]['sites']],float) for z in ids}
best={}  # attraction -> (d, place, zone): the nearest site of any of these places
for z in ids:
    f=P[z]['frame']; s=sites[z]; x=LF.W.R_KM*1000*np.radians(A[:,0]-f['lon'])*math.cos(math.radians(f['lat'])); y=LF.W.R_KM*1000*np.radians(A[:,1]-f['lat']); c=np.floor(s[:,:2]/600)
    for k in np.flatnonzero((x>s[:,0].min()-1800)&(x<s[:,0].max()+1800)&(y>s[:,1].min()-1800)&(y<s[:,1].max()+1800)):
        q=np.flatnonzero((abs(c[:,0]-math.floor(x[k]/600))<=2)&(abs(c[:,1]-math.floor(y[k]/600))<=2))
        if len(q):
            d=np.hypot(s[q,0]-x[k],s[q,1]-y[k]); i=q[d.argmin()]
            if d.min()<best.get(k,(1e9,))[0]: best[k]=(d.min(),z,int(s[i,4]))
for z in ids:
    p=P[z]; n=len(p['zones']); s=sites[z]; pop=np.bincount(s[:,4].astype(int),s[:,2],n); v=np.zeros(n); hol=np.zeros(n)
    for h in p['hol']: v[int(h[0])]+=h[3]; hol[int(h[0])]+=h[1]
    for k,(d,q,i) in best.items():
        if q==z: v[i]+=max(A[k,2],0)
    cp=np.array(p['cell_pop'],float); u=np.maximum(cp,1)/R['u_ref_people']; at_=s[:,2]+2*s[:,3]; inc=float(m.inc[m.at[z]]); zi=s[:,4].astype(int)
    inc=min(inc,1.)**R['eps']; w=at_*inc*s[:,2].sum()/at_.sum(); ta=np.bincount(zi,w*u**R.get('th',R.get('theta',.75)),n)+hol*inc; near=np.bincount(zi,w,n); print(z,'zones\' ta over the row\'s %.4f'%(ta.sum()/m.ta[m.at[z]]))
    t=tr(v,pop); res=float((pop*t).sum()/pop.sum())
    Z[z]=dict(pop=pop,t=t,hol=hol,v=v,res=res,far=float((ta*t).sum()/ta.sum()),near=float((near*t).sum()/near.sum()),place=float(tr(v.sum(),pop.sum())))
flat=m.day; tl=m.tilt; print('flat %.4f tilt %.4f'%(flat,tl))
REAL={'nyc-mim':'58.4','nyc-orl':'28.0','nyc-tap':'13.6','nyc-cic':'27.3','nyc-lsn':'13.8'}
for q in ten:
    a,b=q.split('-'); i,j=m.at[a],m.at[b]; tot=[0,0,0,0]
    for x,y,xi,yi in((a,b,i,j),(b,a,j,i)):
        J=np.array([yi]); g,t=(float(np.asarray(k).ravel()[0]) for k in m.directed(xi,J,m.km(xi,J)))
        tot[0]+=g+t; tot[1]+=(g*(1+tl*(Z[x]['res']+Z[y]['near']))+t*(1+tl*(Z[x]['res']+Z[y]['far'])))*flat; tot[3]+=t
    w=tot[0]; print('%s weekday %.1f | panel %.1f | riders, both cities open %.1f (factor %.3f) | our table %.1f (%.3f) | real %s'%(q,w/1e3,w*flat/1e3,tot[1]/1e3,tot[1]/w,w*float(m.average_day(m.tour(i),m.tour(j)))/1e3,float(m.average_day(m.tour(i),m.tour(j))),REAL[q]))
