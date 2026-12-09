"""Fast deterministic rendering of the actual simulated states and spike events."""
import numpy as np
import subprocess
from PIL import Image,ImageDraw,ImageFont
from locomotion_v1 import NODES,EDGES,PORTS

def animate(sim,out):
    W,H=1120,680;fps=18;speed=6;scale=54;ox=96;oy=486
    def xy(p):return (ox+float(p[0])*scale,oy-float(p[1])*scale)
    def font(n,bold=False):
        try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        except OSError: return ImageFont.load_default(size=n)
    f12=font(12);f13=font(13);f14=font(14);f16=font(16);f18=font(18,True);f22=font(22,True);f30=font(30,True)
    ink='#173344';muted='#53606b';teal='#087e83';purple='#7356a5';gold='#d99706'
    base=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(base)
    d.text((32,22),'Neuromorphic maze navigation | Version 4',font=f30,fill=ink)
    d.text((33,66),'Spiking half-centres · rebound synapses · persistent memory · articulated locomotion | playback 6×',font=f14,fill=muted)
    d.rounded_rectangle((24,108,680,574),radius=10,fill='#dce2e5')
    polys=[sim.maze.free] if sim.maze.free.geom_type=='Polygon' else list(sim.maze.free.geoms)
    for p in polys:
        d.polygon([xy(x) for x in p.exterior.coords],fill='#f4f4ef',outline='#89949b',width=2)
        for hole in p.interiors:d.polygon([xy(x) for x in hole.coords],fill='#dce2e5',outline='#89949b',width=2)
    for a,b in EDGES:d.line([xy(NODES[a]),xy(NODES[b])],fill='#c4cbd0',width=1)
    for v,p in NODES.items():
        x,y=xy(p);d.ellipse((x-3,y-3,x+3,y+3),fill='#aeb8bf');d.text((x,y-18),v,anchor='ms',font=f14,fill=muted)
    x,y=xy(NODES['G']);d.ellipse((x-11,y-11,x+11,y+11),fill='#f8e9ba',outline=gold,width=2);d.text((x,y+20),'GOAL',anchor='mt',font=f12,fill='#986816')
    d.text((710,108),'NAVIGATION NETWORK',font=f14,fill=muted);d.text((710,227),'Current junction memory',font=f18,fill=ink)
    d.text((710,378),'Active burst plateaus',font=f18,fill=ink);d.text((710,448),'Recent neural spikes',font=f18,fill=ink)
    left=773;right=1080;ytop=485;dy=16
    for i in range(4):
        for j in range(2):
            yy=ytop+(2*i+j)*dy;d.text((710,yy),f'J{i+1} {"L" if j==0 else "R"}',font=f12,fill=muted,anchor='lm');d.line((left,yy,right,yy),fill='#e9eef0',width=1)
    for t in [-1.5,-1.,-.5,0.]:
        x=left+(t+1.5)/1.5*(right-left);d.line((x,ytop-8,x,ytop+7*dy+8),fill='#d9e0e2');d.text((x,ytop+7*dy+13),f'{t:g}',font=f12,fill=muted,anchor='mt')
    d.text(((left+right)//2,ytop+7*dy+30),'Time relative to neural state (s)',font=f12,fill=muted,anchor='mt')
    ts=np.array([f['t'] for f in sim.frames]);times=np.arange(0,sim.t+speed/fps,speed/fps);indices=np.clip(np.searchsorted(ts,times,side='right')-1,0,len(ts)-1);indices=np.r_[indices,[len(ts)-1]*24]
    sp=np.asarray(sim.snake.hco.spikes);poses=np.array([f['pos'] for f in sim.frames]);idxmap=sim.mem.idx
    def frame(idx):
        f=sim.frames[idx];im=base.copy();d=ImageDraw.Draw(im);bits=f['bits'];cur=f['current'];b=bits[idxmap[cur]];avail,_=sim.maze.sense(cur)
        marks=0
        for a,z in EDGES:
            p=next(p for p,t in sim.maze.adj[a].items() if t==z)
            if bits[idxmap[a],1+p]:d.line([xy(NODES[a]),xy(NODES[z])],fill='#b5dbd5',width=9);marks+=1
        # Actual center-of-mass trace and all six link vertices.
        if idx:d.line([xy(x) for x in poses[:idx+1:2]],fill='#64a2a3',width=2)
        v=[xy(x) for x in f['verts']]
        for j in range(5):
            c='#24636c' if j%2==0 else '#3d8990';d.line(v[j:j+2],fill=c,width=11)
            for x,y in v[j:j+2]:d.ellipse((x-5,y-5,x+5,y+5),fill=c)
        for x,y in v[1:-1]:d.ellipse((x-2,y-2,x+2,y+2),fill='#e8f4f2')
        x,y=v[0];d.ellipse((x-6,y-6,x+6,y+6),fill=gold,outline='white')
        d.text((710,133),f['mode'],font=f22,fill=ink)
        d.text((710,170),f"Junction {cur}"+(f" → {f['target']}" if f['target'] else ''),font=f16,fill=muted)
        d.text((710,196),f"{len(f['route'])-1} / {2*len(EDGES)} traversals (bound)",font=f14,fill=muted)
        for i,p in enumerate(PORTS):
            x=710+i*95;d.text((x+38,254),p,font=f14,fill=muted,anchor='mt');d.rounded_rectangle((x,277,x+76,311),radius=5,fill='#bde1da' if b[1+i] else '#eef1f2');d.text((x+38,294),'—' if not avail[i] else 'SET' if b[1+i] else '0',font=f14,fill=ink,anchor='mm')
        pp=np.flatnonzero(b[5:9]);d.text((710,322),'Parent: '+(PORTS[pp[0]] if len(pp) else 'none'),font=f14,fill=muted)
        d.text((710,345),'Selected: '+(PORTS[f['winner']] if 0<=f['winner']<4 else 'fallback' if f['winner']==4 else '—'),font=f14,fill=ink)
        for i in range(4):
            x=710+i*95;d.text((x,415),f'J{i+1}',font=f12,fill=muted,anchor='lm')
            for j in range(2):d.rounded_rectangle((x+22+j*23,403,x+41+j*23,426),radius=3,fill=[teal,purple][j] if f['burst'][i,j] else '#e9eef0')
        t=f['neural_t'];s=sp[np.searchsorted(sp[:,0],t-1.5):np.searchsorted(sp[:,0],t,side='right')]
        for tt,i,j in s:
            x=left+(tt-t+1.5)/1.5*(right-left);yy=ytop+(int(i)*2+int(j))*dy;d.line((x,yy-5,x,yy+5),fill=[teal,purple][int(j)],width=1)
        d.text((1080,453),f"Motor gate {f['drive']:.2f}",font=f12,fill=muted,anchor='rt')
        d.text((32,606),f"Simulation t = {f['t']:6.1f} s  |  Marked corridors: {marks} / {len(EDGES)}",font=f16,fill=ink)
        d.text((32,634),'Continuous CPG and body dynamics. Ideal local sensory and steering interfaces.',font=f13,fill=muted)
        return im
    args=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'snake_maze_v4.mp4')]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    for idx in indices:proc.stdin.write(frame(idx).tobytes())
    proc.stdin.close();assert proc.wait()==0
    frame(len(sim.frames)-1).save(out/'final.png')
