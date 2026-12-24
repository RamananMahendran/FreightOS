from pathlib import Path
import sys,json,wave,textwrap,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'demo/deps'))
import imageio_ffmpeg
FF=imageio_ffmpeg.get_ffmpeg_exe()
chapters=json.loads((ROOT/'chapters.json').read_text())
scenes=json.loads((ROOT/'scenes.json').read_text())
assert len(chapters)==len(scenes)==17
start=chapters[0]['start']; duration=chapters[-1]['end']-start
with wave.open(str(ROOT/'voice-0-0.wav')) as w: sr=w.getframerate()
audio=np.zeros(round((duration+.2)*sr),dtype=np.int16)
subs=[]
for chapter in chapters:
    i=chapter['index']; at=chapter['start']-start+.3
    for j,line in enumerate(scenes[i]['lines']):
        with wave.open(str(ROOT/f'voice-{i}-{j}.wav')) as w:
            assert w.getframerate()==sr and w.getnchannels()==1
            data=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16)
        a=round(at*sr); audio[a:a+len(data)]=data
        end=at+len(data)/sr
        subs.append((at,end,line)); at=end+.35
    assert at<chapter['end']-start+.2,(chapter,at)
with wave.open(str(ROOT/'walkthrough-narration.wav'),'wb') as w:
    w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes(audio.tobytes())
def ass_time(t):
    cs=round(t*100);return f'{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}'
def srt_time(t):
    ms=round(t*1000);return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
ass='''[Script Info]
ScriptType: v4.00+
PlayResX: 1600
PlayResY: 1120
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Segoe UI,27,&H00FFFFFF,&H000000FF,&H000B1007,&H000B1007,0,0,0,0,100,100,0,0,1,0,0,2,65,65,25,1
Style: Chapter,Segoe UI,22,&H00D1DF52,&H000000FF,&H001E1107,&H001E1107,-1,0,0,0,100,100,0,0,3,8,0,8,410,410,28,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
srt=[]
for i,(a,b,line) in enumerate(subs):
    wrapped=r'\N'.join(textwrap.wrap(line,width=104))
    ass+=f'Dialogue: 0,{ass_time(a)},{ass_time(b)},Caption,,0,0,0,,{wrapped}\n'
    srt.append(f'{i+1}\n{srt_time(a)} --> {srt_time(b)}\n{line}\n')
for chapter in chapters:
    ass+=f"Dialogue: 1,{ass_time(chapter['start']-start)},{ass_time(chapter['end']-start)},Chapter,,0,0,0,,{chapter['title']}\n"
(ROOT/'captions.ass').write_text(ass,encoding='utf8')
(ROOT/'FreightOS-walkthrough.srt').write_text('\n'.join(srt),encoding='utf8')
metadata=';FFMETADATA1\ntitle=FreightOS - Live Application Walkthrough\n'
for c in chapters:
    metadata+=f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round((c['start']-start)*1000)}\nEND={round((c['end']-start)*1000)}\ntitle={c['title']}\n"
(ROOT/'chapters.ffmeta').write_text(metadata,encoding='utf8')
raw=Path((ROOT/'raw_path.txt').read_text().strip())
cmd=[FF,'-y','-ss',str(start),'-i',str(raw),'-i',str(ROOT/'walkthrough-narration.wav'),'-i',str(ROOT/'chapters.ffmeta'),'-map','0:v:0','-map','1:a:0','-map_metadata','2','-map_chapters','2','-t',str(duration),'-vf',"pad=1600:1120:0:0:color=0x07111e,ass=captions.ass",'-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-af','loudnorm=I=-16:TP=-1.5:LRA=11','-movflags','+faststart',str(ROOT/'FreightOS-screen-walkthrough.mp4')]
print('Exporting',round(duration,1),'seconds',flush=True)
with (ROOT/'export.log').open('w') as log: subprocess.run(cmd,cwd=ROOT,stderr=log,check=True)
check=subprocess.run([FF,'-v','error','-i',str(ROOT/'FreightOS-screen-walkthrough.mp4'),'-f','null','-'],capture_output=True,text=True)
assert check.returncode==0 and not check.stderr,check.stderr
# Also provide the original screen capture, trimmed only at startup and finish.
subprocess.run([FF,'-y','-ss',str(start),'-i',str(raw),'-t',str(duration),'-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(ROOT/'FreightOS-screen-only.mp4')],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
notes=['# FreightOS live screen recording','',f'Duration: {duration/60:.2f} minutes. Captured from the actual React dashboard connected to local Module 4 and Module 5 services. All visible controls, proposals, results, and replay were executed during this recording.','',
'- FreightOS-screen-walkthrough.mp4: narrated walkthrough with chapter labels and burned-in captions.',
'- FreightOS-screen-only.mp4: the same continuous browser capture without narration or overlays (except the recording cursor).',
'- FreightOS-walkthrough.srt: subtitle file.',
'- verification.json: observed run summaries and validation results.',
'','The demo uses the existing Module 2 forecast export and Chennai OSM snapshot. It does not retrain a forecasting model. Copilot uses its explicit grounded fallback (Use LLM disabled). No live railway commands are sent.','',
'Narration: Microsoft Zira Desktop. The source application was not modified. A cyan pointer indicator was added only to make browser interactions visible.','', '## Chapters','']
for c in chapters:
    t=int(c['start']-start); notes.append(f"- {t//60:02}:{t%60:02} — {c['title']}")
(ROOT/'README.md').write_text('\n'.join(notes),encoding='utf8')
print('EXPORT AND DECODE PASS',flush=True)
