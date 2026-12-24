from pathlib import Path
import json, sys, wave, math, subprocess, textwrap
import numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'deps'))
import imageio_ffmpeg
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PROJECT = ROOT.parent.parent
SCENES = json.loads((ROOT / 'scenes.json').read_text())
W,H,FPS=1600,900,24
BG='#07111e'; FG='#edf6ff'; MUTED='#91a8be'; CYAN='#52dfd1'; RED='#ff898c'
@lru_cache(maxsize=128)
def font(n,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib.ttf' if bold else 'segoeui.ttf'),n)
F={n:font(n) for n in [18,20,22,24,28,30,32,36,44,52,64,92]}
def txt(d,xy,s,n=28,fill=FG,bold=False):
    d.text(xy,s,font=font(n,bold) if bold else F[n],fill=fill)
def wrap(d,s,n,width):
    if '\n' in s:
        return [line for part in s.split('\n') for line in wrap(d,part,n,width)]
    lines=[]; line=''
    for word in s.split():
        test=(line+' '+word).strip()
        if d.textlength(test,font=F[n])>width and line: lines.append(line); line=word
        else: line=test
    return lines+[line]
def para(d,xy,s,n=28,width=650,fill=MUTED):
    for k,line in enumerate(wrap(d,s,n,width)): txt(d,(xy[0],xy[1]+k*(n+10)),line,n,fill)
def card(d,box,title,value,color=CYAN):
    d.rounded_rectangle(box,18,fill='#102235',outline='#20364c',width=2)
    txt(d,(box[0]+22,box[1]+18),title,20,MUTED)
    size=36
    while d.textlength(value,font=font(size,True))>box[2]-box[0]-44: size-=1
    txt(d,(box[0]+22,box[1]+54),value,size,color,True)
shots={k:Image.open(PROJECT/'submission/evidence'/v).convert('RGB') for k,v in {'baseline':'01-source.png','approve':'02-approved.png','reject':'03-rejected.png','replay':'04-replay.png'}.items()}
audio=[]; timings=[]; now=0; sr=None
for i,scene in enumerate(SCENES):
    start=now; caps=[]
    for j,line in enumerate(scene['lines']):
        with wave.open(str(ROOT/f'voice-{i}-{j}.wav'),'rb') as w:
            sr=w.getframerate(); assert w.getnchannels()==1 and w.getsampwidth()==2
            raw=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16)
        silence=np.zeros(round(sr*.22),dtype=np.int16)
        audio.extend([silence,raw,silence]); dur=(len(raw)+len(silence)*2)/sr
        caps.append((now,now+dur,line)); now+=dur
    pad=.55; audio.append(np.zeros(round(sr*pad),dtype=np.int16)); now+=pad
    timings.append((start,now,caps))
with wave.open(str(ROOT/'narration.wav'),'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(np.concatenate(audio).tobytes())
def stamp(t):
    ms=round(t*1000); return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
srt=[]
for _,_,caps in timings:
    for a,b,s in caps: srt.append(f'{len(srt)+1}\n{stamp(a)} --> {stamp(b)}\n{s}\n')
(ROOT/'FreightOS-demo.srt').write_text('\n'.join(srt),encoding='utf8')

def shot(im,key,box,p,crop=None):
    src=shots[key]
    if crop: src=src.crop(crop)
    tw,th=box[2]-box[0],box[3]-box[1]
    src=ImageOps.contain(src,(tw,th),Image.Resampling.LANCZOS)
    # Gentle camera move over the original evidence image.
    z=1+.012*p
    larger=src.resize((round(src.width*z),round(src.height*z)),Image.Resampling.BICUBIC)
    src=larger.crop(((larger.width-src.width)//2,(larger.height-src.height)//2,(larger.width+src.width)//2,(larger.height+src.height)//2))
    x=box[0]+(tw-src.width)//2; y=box[1]+(th-src.height)//2
    im.paste(src,(x,y)); ImageDraw.Draw(im).rounded_rectangle((x-2,y-2,x+src.width+2,y+src.height+2),8,outline='#36516a',width=2)

def render(i,t):
    a,b,caps=timings[i]; p=(t-a)/(b-a); s=SCENES[i]; kind=s['kind']
    im=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(im)
    for x in range(0,W,80): d.line((x,0,x,H),fill='#0a1929')
    for y in range(0,H,80): d.line((0,y,W,y),fill='#0a1929')
    txt(d,(64,32),'FREIGHTOS',24,CYAN,True)
    txt(d,(1100,36),'RECORDED PROJECT DEMO',18,MUTED)
    d.line((64,84,1536,84),fill='#20364c',width=2)
    txt(d,(64,112),s['label'],20,CYAN)
    if kind=='intro':
        shot(im,'baseline',(750,175,1535,745),p,crop=(330,90,1200,945))
        txt(d,(64,230),'FreightOS',92,FG,True)
        para(d,(68,355),'Freight rail planning, tested in a digital twin.',44,650,FG)
        txt(d,(68,520),'PLAN  /  SIMULATE  /  VERIFY',24,CYAN)
        para(d,(68,590),'A short walkthrough of the verified Chennai demonstration.',28,590)
    elif kind=='pipeline':
        txt(d,(64,180),s['title'],52,FG,True)
        labels=[('01','Route data','Rail network'),('02','Forecast','Cargo demand'),('03','Optimize','Allocate & schedule'),('04','Digital twin','Simulate the plan'),('05','Safe Copilot','Confirm & verify')]
        active=min(4,int(p*5))
        for j,(num,title,sub) in enumerate(labels):
            x=64+j*300
            d.rounded_rectangle((x,340,x+270,570),22,fill='#102235',outline=CYAN if j<=active else '#20364c',width=3)
            txt(d,(x+24,362),num,32,CYAN)
            txt(d,(x+24,425),title,30,FG,True)
            txt(d,(x+24,482),sub,20,MUTED)
            if j<4: txt(d,(x+276,430),'›',28,CYAN)
        para(d,(64,650),'One workflow: demand → plan → simulation → checked decision',32,1450,FG)
    elif kind=='baseline':
        txt(d,(64,180),'Run the',44,FG,True); txt(d,(64,235),'digital twin',44,FG,True)
        card(d,(64,340,470,460),'DEMO SCENARIO','60 cargos / 10 trains')
        card(d,(64,480,470,600),'SIMULATION RESULT','0 safety violations')
        para(d,(64,645),'5 corridors • WAG-12B\nMoving block enabled',24,410)
        shot(im,'baseline',(520,175,1535,760),p)
    elif kind in ('approve','reject'):
        color=CYAN if kind=='approve' else RED
        para(d,(64,185),s['title'],52,780,FG)
        command='Hold TRAIN_BOXNHL_004 for 2 hours' if kind=='approve' else 'Test headway of 10 seconds for TRAIN_BOXNHL_004'
        d.rounded_rectangle((64,345,800,455),18,fill='#102235',outline='#36516a')
        para(d,(88,365),command,28,680,FG)
        txt(d,(64,500),'01  Confirm the grounded intent',28,MUTED)
        txt(d,(64,552),'02  Evaluate in the digital twin',28,MUTED)
        card(d,(64,625,800,745),'RECORDED DECISION','APPROVED • 0 violations' if kind=='approve' else 'REJECTED • clearance failure',color)
        shot(im,kind,(870,166,1515,760),p,crop=(1214,375 if kind=='approve' else 345,1567,900))
    elif kind=='replay':
        txt(d,(64,180),'Replay the',44,FG,True); txt(d,(64,235),'evaluated run',44,FG,True)
        card(d,(64,340,510,460),'EVENT TIME','01:00:10',RED)
        card(d,(64,480,510,600),'DEPARTURE CLEARANCE','-654.9 m gap',RED)
        para(d,(64,638),'Original plan preserved.\nDecision linked to its audit.',24,440)
        shot(im,'replay',(550,175,1535,760),p)
    else:
        txt(d,(64,220),'Plan smarter.',64,FG,True)
        txt(d,(64,310),'Test first.',64,CYAN,True)
        for j,(title,value) in enumerate([('PLANNING','Demand + optimization'),('VALIDATION','Digital-twin simulation'),('TRACEABILITY','Confirmation + audit + replay')]):
            card(d,(64+j*500,480,534+j*500,610),title,value)
        para(d,(64,682),'Demonstration in a simulation sandbox • no live railway dispatch',24,1450)
    d=ImageDraw.Draw(im)
    d.rectangle((0,790,W,900),fill='#040c16')
    caption=next((s for ca,cb,s in caps if ca<=t<cb),caps[-1][2])
    lines=wrap(d,caption,28,1450)
    for j,line in enumerate(lines):
        width=d.textlength(line,font=F[28]); txt(d,((W-width)/2,807+j*36),line,28,FG)
    d.rectangle((0,892,int(W*t/now),900),fill=CYAN)
    # Short fades avoid abrupt scene changes, while keeping captions legible.
    fade=min(1,(t-a)/.25,(b-t)/.25)
    if fade<1: im=Image.blend(Image.new('RGB',(W,H),BG),im,max(0,fade))
    return im

if __name__=='__main__':
    print(f'Rendering {now:.1f}s, {W}x{H}, {FPS}fps',flush=True)
    for i,(a,b,_) in enumerate(timings): render(i,(a+b)/2).save(ROOT/f'preview-{i}.jpg',quality=90)
    cmd=[FFMPEG,'-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i',str(ROOT/'narration.wav'),'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-af','loudnorm=I=-16:TP=-1.5:LRA=11','-movflags','+faststart','-shortest',str(ROOT/'FreightOS-demo.mp4')]
    with (ROOT/'render.log').open('w') as log:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
        for frame in range(math.ceil(now*FPS)):
            t=frame/FPS; i=next((i for i,(a,b,_) in enumerate(timings) if a<=t<b),len(timings)-1)
            proc.stdin.write(render(i,t).tobytes())
            if frame%240==0: print(f'{t:.0f}/{now:.0f}s',flush=True)
        proc.stdin.close(); code=proc.wait(); assert code==0,code
    (ROOT/'README.md').write_text('# FreightOS presentation demo\n\nNarrated MP4 with burned-in captions, edited from the verified 18 December 2026 dashboard screenshots. This is an evidence-based walkthrough, not a new live screen recording.\n\nDuration: '+str(round(now,1))+' seconds. Resolution: 1600 x 900, 24 fps.\n\nSource: submission/Final-report.md, submission/evidence/acceptance.json, and the four evidence screenshots.\n\nFiles: FreightOS-demo.mp4 (presentation-ready), FreightOS-demo.srt (subtitles), scenes.json (editable script). Narration: Windows Microsoft Zira.\n\nTo rebuild: run narrate.ps1, then python render.py. The local deps folder contains imageio-ffmpeg.\n',encoding='utf8')
    print('DONE',flush=True)
