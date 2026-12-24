"""Record actual browser interactions against the project's local services."""
from pathlib import Path
import os, sys, json, time, wave, shutil
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'submission'))
sys.path.insert(0,str(ROOT/'output/demo/deps'))
import imageio_ffmpeg
os.environ['PLAYWRIGHT_BROWSERS_PATH']=str(OUT/'browser-tools')
os.environ['PYTHONUTF8']='1'
os.environ.pop('SSLKEYLOGFILE',None)
encoder=OUT/'browser-tools/ffmpeg-1013/ffmpeg-win64.exe'
encoder.parent.mkdir(parents=True,exist_ok=True)
if not encoder.exists(): shutil.copyfile(imageio_ffmpeg.get_ffmpeg_exe(),encoder)
import browser_acceptance as app
from playwright.sync_api import sync_playwright,expect
SCENES=json.loads((OUT/'scenes.json').read_text())

def main():
    chapters=[]; results={}; errors=[]
    with app.servers(OUT/'audit.jsonl'),sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
        ctx=browser.new_context(viewport={'width':1600,'height':1000},record_video_dir=str(OUT/'raw'),record_video_size={'width':1600,'height':1000})
        page=ctx.new_page(); origin=time.monotonic(); page.set_default_timeout(60000)
        page.on('pageerror',lambda e:errors.append(str(e)))
        video=page.video
        def wait(s): page.wait_for_timeout(s*1000)
        def btn(name): return page.get_by_role('button',name=name,exact=True).last
        def move(loc):
            loc.scroll_into_view_if_needed(); b=loc.bounding_box()
            page.mouse.move(b['x']+b['width']/2,b['y']+b['height']/2,steps=16); wait(.35)
        def click(loc): move(loc); loc.click(); wait(.5)
        def toggle(label,on):
            loc=page.locator('label').filter(has=page.get_by_text(label,exact=True)).locator('input')
            if loc.is_checked()!=on: click(loc)
        def pause():
            if page.get_by_title('Pause',exact=True).count(): click(page.get_by_title('Pause',exact=True))
        def play():
            if page.get_by_title('Play',exact=True).count(): click(page.get_by_title('Play',exact=True))
        def run():
            old=page.get_by_test_id('displayed-run').inner_text(); click(btn('Run Digital Twin'))
            expect(page.get_by_test_id('displayed-run')).not_to_have_text(old,timeout=60000)
            wait(.5); rid=page.get_by_test_id('displayed-run').inner_text()
            payload=app.simulator.get_run(rid)
            results[rid]={'summary':payload['summary'],'verdict':payload['verdict'],'safety_events':payload['safety_events']}
            return payload
        def seek(t):
            slider=page.locator('#sim-timeline-scrubber'); move(slider)
            b=slider.bounding_box(); lo=float(slider.get_attribute('min')); hi=float(slider.get_attribute('max'))
            x=b['x']+8+(b['width']-16)*max(0,min(1,(t-lo)/(hi-lo)))
            page.mouse.click(x,b['y']+b['height']/2); wait(.3)
            delta=int(t)-int(float(slider.input_value()))
            if abs(delta)<=150:
                for _ in range(abs(delta)): slider.press('ArrowRight' if delta>0 else 'ArrowLeft')
            wait(1)
        def ask(query):
            loc=page.locator('#copilot-query-input'); click(loc); loc.press_sequentially(query,delay=33)
            with page.expect_response(app.BASE+'/api/v1/copilot/chat') as response: click(btn('Send to Copilot'))
            data=response.value.json(); assert response.value.ok; wait(.7); return data
        def decision():
            with page.expect_response(app.BASE+'/api/v1/triage-validation') as response: click(btn('Confirm & Run Gate 2'))
            data=response.value.json(); assert response.value.ok,data; wait(.5); return data
        def audit(): click(btn('View audit record')); page.get_by_test_id('audit-record').last.scroll_into_view_if_needed(); wait(1)
        @contextmanager
        def chapter(i):
            start=time.monotonic()-origin; print('CHAPTER',i,SCENES[i]['title'],flush=True)
            yield
            length=0
            for j in range(len(SCENES[i]['lines'])):
                with wave.open(str(OUT/f'voice-{i}-{j}.wav')) as w: length+=w.getnframes()/w.getframerate()+.35
            elapsed=time.monotonic()-origin-start
            wait(max(1.5,length+1.4-elapsed))
            page.screenshot(path=OUT/f'chapter-{i:02}.png')
            chapters.append({'index':i,'title':SCENES[i]['title'],'start':start,'end':time.monotonic()-origin})
            (OUT/'chapters.json').write_text(json.dumps(chapters,indent=2))
        try:
            page.goto(app.BASE,wait_until='domcontentloaded')
            expect(btn('Run Digital Twin')).to_be_enabled(timeout=90000)
            expect(page.get_by_test_id('displayed-run')).not_to_have_text('')
            # A presentation cursor only: application state and responses are untouched.
            page.evaluate("""() => {const p=document.createElement('div');p.id='demo-cursor';p.style.cssText='position:fixed;pointer-events:none;z-index:2147483647;width:20px;height:20px;border:2px solid #67e8f9;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 5px #22d3ee22;left:800px;top:500px';document.body.append(p);document.addEventListener('mousemove',e=>{p.style.left=e.clientX+'px';p.style.top=e.clientY+'px'});document.addEventListener('mousedown',()=>p.style.background='#67e8f977');document.addEventListener('mouseup',()=>p.style.background='transparent')}""")
            wait(1)
            if '--probe' in sys.argv:
                page.screenshot(path=OUT/'probe.png'); print(page.locator('body').inner_text()[:1800],flush=True); return
            with chapter(0):
                click(btn('300x')); wait(2); pause()
            with chapter(1):
                click(btn('60 units')); move(page.locator('#loco-select'))
                page.locator('#loco-select').select_option('WAG_12B'); wait(1)
                toggle('Yard Loading & Dwell',False)
            with chapter(2):
                baseline=run(); assert baseline['verdict']=='ACCEPT'; wait(4)
            with chapter(3):
                pause(); tid=baseline['trains'][0]['train_id']
                click(page.get_by_role('button').filter(has=page.get_by_text(tid,exact=True)).last)
                slider=page.locator('#sim-timeline-scrubber'); min_t=float(slider.get_attribute('min')); max_t=float(slider.get_attribute('max'))
                seek(min_t+(max_t-min_t)*.28); click(btn('60x')); play(); wait(3); pause()
            with chapter(4):
                click(btn('REST Replay')); expect(btn('Run Digital Twin')).to_be_enabled()
                click(page.get_by_title('Restart',exact=True)); click(btn('300x')); play(); wait(4); pause()
            with chapter(5):
                toggle('Yard Loading & Dwell',True); yard=run(); pause()
                dwell=next((f for f in yard['frames'] if any(e['state']=='dwelling' for e in f['events'])),None)
                if dwell: seek(dwell['t'])
            with chapter(6):
                toggle('Yard Loading & Dwell',False); toggle('Inject Mid-Line Breakdown',True); broken=run(); pause()
                dwell=next(f for f in broken['frames'] if any(e['state']=='dwelling' and e['position_km']>=29 for e in f['events']))
                seek(dwell['t']); train=next(e['train_id'] for e in dwell['events'] if e['state']=='dwelling' and e['position_km']>=29)
                click(page.get_by_role('button').filter(has=page.get_by_text(train,exact=True)).last)
            with chapter(7):
                toggle('Inject Mid-Line Breakdown',False); toggle('30s Headway Stress',True); toggle('V2V Moving-Block',False)
                stress=run(); pause(); assert stress['safety_events']
                click(page.get_by_text(stress['safety_events'][0]['kind'],exact=True).first)
            with chapter(8):
                toggle('V2V Moving-Block',True); protected=run(); pause()
                if protected['safety_events']: click(page.get_by_text(protected['safety_events'][0]['kind'],exact=True).first)
            with chapter(9):
                toggle('30s Headway Stress',False); source=run(); pause(); assert source['verdict']=='ACCEPT'
                source_id=source['run_id']; fleet=source['trains']
                target=next(t for t in reversed(fleet) if sum(x['segment_id']==t['segment_id'] for x in fleet)==2)
                tid=target['train_id']; results['source_id']=source_id; results['target']=tid
            with chapter(10):
                click(btn('Safe Copilot')); click(page.locator('#copilot-use-llm'))
                assert not page.locator('#copilot-use-llm').is_checked()
                with page.expect_response(app.BASE+'/api/v1/copilot/chat') as response: click(btn('Coal Corridors'))
                assert response.value.ok
                ground=page.get_by_text('Retrieved Ground Truth',exact=False).last
                click(ground); wait(1)
            with chapter(11):
                with page.expect_response(app.BASE+'/api/v1/copilot/chat') as response: click(btn('Hallucination Guard'))
                assert not response.value.json()['parsed_intent']['grounding_valid']
                expect(page.get_by_text('Hallucination Flag',exact=True)).to_be_visible()
            with chapter(12):
                parsed=ask(f'Hold {tid} for 2 hours'); assert parsed['parsed_intent']['grounding_valid']
                with page.expect_response(app.BASE+'/api/v1/triage-validation') as response: click(btn('Test Unconfirmed'))
                assert response.value.status==422
                expect(page.get_by_text('HTTP 422:',exact=False)).to_be_visible()
            with chapter(13):
                approved=decision(); assert approved['status']=='APPROVED_FOR_DISPATCH'; audit(); results['approved']=approved
            with chapter(14):
                ask(f'Test headway of 10 seconds for {tid}')
                rejected=decision(); assert rejected['status']=='REJECTED_BY_SIMULATOR'; audit(); results['rejected']=rejected
                expect(page.get_by_test_id('displayed-run')).to_have_text(source_id)
            with chapter(15):
                rid=rejected['evaluated_run_id']
                with page.expect_response(app.BASE+app.RUNS+rid) as response: click(btn('Replay evaluated run '+rid))
                payload=response.value.json(); assert payload['run_id']==rid
                click(page.get_by_role('button',name='Fleet & Alerts',exact=False)); pause()
                hazard=payload['safety_events'][0]; click(page.get_by_text(hazard['kind'],exact=True).first)
                expect(page.locator('#sim-timeline-scrubber')).to_have_value(str(int(hazard['t'])))
                results['replay']=payload['summary']; assert app.simulator.get_run(source_id)==source
            with chapter(16):
                click(btn('30x')); play(); wait(3); pause()
            assert not errors,errors
            (OUT/'verification.json').write_text(json.dumps({'page_errors':errors,'source_unchanged':True,'results':results},indent=2),encoding='utf8')
            print('RECORDING PASS',flush=True)
        except Exception:
            page.screenshot(path=OUT/'failure.png'); print(page.locator('body').inner_text()[-3000:],flush=True); raise
        finally:
            ctx.close(); path=video.path(); (OUT/'raw_path.txt').write_text(str(path)); browser.close()

if __name__=='__main__': main()
