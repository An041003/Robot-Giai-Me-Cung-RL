"""Exercise the Phone HIL browser UI with explicitly SYNTHETIC frames and localhost Arena."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

import cv2
import websockets
from verify_workbench_browser import Browser, browser_targets

from maze_robot.app.phone_hil_server import HilSession, PhoneHilServer
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import HardwareConfig
from maze_robot.integration.closed_loop import ClosedLoopConfig
from maze_robot.integration.virtual_arena import VirtualArenaEngine, VirtualArenaHttpServer
from maze_robot.vision.calibration import render_calibrated_scene
from maze_robot.vision.roi import RoiTrackingConfig

ROOT=Path(__file__).resolve().parents[1]
ARTIFACTS=ROOT/"artifacts"


async def verify(port: int) -> None:
    targets=await asyncio.to_thread(browser_targets,port)
    page=next(p for p in targets if p["type"]=="page")
    maze=MazeMap.from_ascii("#####\n#S..#\n#.#.#\n#..G#\n#####")
    engine=VirtualArenaEngine(maze)
    frame,_=engine.render_frame()
    ok,jpg=cv2.imencode('.jpg',frame)
    assert ok
    image_data=base64.b64encode(jpg.tobytes()).decode('ascii')
    moved_frame,_=render_calibrated_scene(maze,robot_world_pose=(.625,.375,0))
    _,moved_jpg=cv2.imencode('.jpg',moved_frame)
    moved_data=base64.b64encode(moved_jpg.tobytes()).decode('ascii')
    with VirtualArenaHttpServer(engine,port=0) as arena:
        session=HilSession(maze,HardwareConfig(mode="virtual_arena",endpoint_url=arena.base_url),
                           planner="bfs",closed_loop_config=ClosedLoopConfig(max_pose_age_s=3),
                           roi_config=RoiTrackingConfig(full_refresh_ms=0))
        with PhoneHilServer(session,host="127.0.0.1",port=0) as server:
            async with websockets.connect(page["webSocketDebuggerUrl"],max_size=20_000_000) as connection:
                browser=Browser(connection)
                await browser.command('Page.enable')
                await browser.command('Runtime.enable')
                await browser.command('Network.enable')
                await browser.command('Network.setExtraHTTPHeaders',
                    {'headers':{'X-Capture-Source':'synthetic_fixture'}})
                await browser.command('Emulation.setDeviceMetricsOverride',{
                    'width':430,'height':1000,'deviceScaleFactor':1,'mobile':True})
                await browser.command('Page.navigate',{'url':server.url()})
                await browser.wait("document.body.innerText.includes('DỪNG KHẨN CẤP')")
                hd_profile = await browser.evaluate('cameraProfile()')
                assert hd_profile == {'width':1920,'height':1080,'jpeg':0.88}
                await browser.click_text('button','Hiệu chuẩn 4 góc')
                await browser.wait("document.getElementById('msg').innerText.includes('Chưa nhận được ảnh camera')")
                translated = await browser.evaluate("""(() => {
                  const raw = {state:'FAILED',command:'STOP',reason:'marker_missing_timeout',
                    x_m:null,y_m:null,theta_rad:null,current_cell:null,target_cell:null,
                    latency_ms:1,recoveries:0};
                  showStatus({telemetry:raw,markers_found:[],auto_mode:false,
                    hardware_mode:'virtual_arena',fps:0});
                  return {state:document.getElementById('st_state').textContent,
                    command:document.getElementById('st_cmd').textContent,reason:raw.reason,
                    permission:cameraError({name:'NotAllowedError'})};
                })()""")
                assert translated['state']=='Đã dừng do lỗi'
                assert 'Mất marker quá lâu' in translated['command']
                assert translated['reason']=='marker_missing_timeout'
                assert 'Chưa được cấp quyền camera' in translated['permission']
                async def send_frame():
                    expression="""(async () => {
                        const binary=atob(IMAGE_DATA), a=new Uint8Array(binary.length);
                        for(let i=0;i<binary.length;i++) a[i]=binary.charCodeAt(i);
                        const r=await fetch('/api/frame?overlay=1',{method:'POST',
                          headers:{'Content-Type':'image/jpeg','X-Capture-Source':'synthetic_fixture'},body:a});
                        const s=await r.json(); if (typeof showStatus==='function') showStatus(s);
                        return {status:r.status,markers:s.markers_found};
                    })()""".replace('IMAGE_DATA',json.dumps(image_data))
                    result=await browser.evaluate(expression)
                    assert result['status']==200 and result['markers']==[0,1,2,3,7]
                await send_frame()
                await browser.click_text('button','Hiệu chuẩn 4 góc')
                await browser.wait("document.getElementById('msg').innerText.includes('Đã hiệu chuẩn bốn góc')")
                await browser.click_text('button','Chạy Tự Động')
                await browser.wait("document.getElementById('st_mode').innerText.includes('TỰ ĐỘNG')")
                # Synthetic native video in an isolated browser/server fixture.
                # This drives the real sendFrame crop/header/fallback code, no webcam.
                await browser.evaluate("""(async () => {
                  window.fixtureCanvas=document.createElement('canvas');
                  fixtureCanvas.width=800;fixtureCanvas.height=800;
                  window.fixtureImage=new Image();fixtureImage.src='data:image/jpeg;base64,'+IMAGE_DATA;
                  await fixtureImage.decode();fixtureCanvas.getContext('2d').drawImage(fixtureImage,0,0);
                  video.srcObject=fixtureCanvas.captureStream(10);await video.play();
                  await new Promise(r=>setTimeout(r,180));await sendFrame();
                })()""".replace('IMAGE_DATA',json.dumps(image_data)))
                assert session.status()['tracking']['last_frame_kind']=='full'
                full_bytes=session.status()['tracking']['last_transport']['payload_bytes']
                await browser.evaluate('sendFrame()')
                assert session.status()['tracking']['last_frame_kind']=='roi'
                roi_bytes=session.status()['tracking']['last_transport']['payload_bytes']
                assert roi_bytes<full_bytes
                assert 'ROI' in await browser.evaluate("document.getElementById('st_capture').innerText")
                await browser.screenshot(ARTIFACTS/'screenshots/phone-roi-synthetic-browser.png')
                await browser.evaluate("""(async () => {
                  const next=new Image();next.src='data:image/jpeg;base64,'+MOVED_DATA;
                  await next.decode();fixtureCanvas.getContext('2d').drawImage(next,0,0);
                  await new Promise(r=>setTimeout(r,180));lastFullCapture=performance.now();
                  await sendFrame();
                })()""".replace('MOVED_DATA',json.dumps(moved_data)))
                assert session.status()['tracking']['request_full_frame']
                assert session.status()['telemetry']['command']=='STOP'
                await browser.evaluate('sendFrame()')
                assert session.status()['tracking']['last_frame_kind']=='full'
                assert session.status()['telemetry']['current_cell']==[3,2]
                assert session.navigator.commands_sent>0
                await browser.click_text('button','DỪNG KHẨN CẤP')
                await browser.wait("document.getElementById('st_mode').innerText.includes('LÁI TAY')")
                exported=session.export_telemetry()
                assert exported['outcome']=='stopped'
                assert exported['capture_source']=='synthetic_fixture'
                assert not session.auto_mode
                assert engine.state_dict()['active_command']=='STOP'
                assert not browser.errors
                (ARTIFACTS/'screenshots').mkdir(exist_ok=True)
                await browser.screenshot(ARTIFACTS/'screenshots/phone-hil-synthetic-browser.png')
                frames_before_monitor=session.status()['frame_count']
                await browser.command('Emulation.setDeviceMetricsOverride',{
                    'width':860,'height':980,'deviceScaleFactor':1,'mobile':False})
                await browser.command('Page.navigate',{'url':server.url()+'/monitor'})
                await browser.wait("document.getElementById('preview')?.naturalWidth > 0")
                assert session.status()['frame_count']==frames_before_monitor
                await browser.click_text('button','Reset lượt')
                await browser.wait("document.getElementById('message').innerText.includes('Đã Reset lượt')")
                await browser.click_text('button','Hiệu chuẩn 4 góc')
                await browser.wait("document.getElementById('message').innerText.includes('Đã hiệu chuẩn')")
                await browser.click_text('button','Chạy tự động')
                await browser.wait("document.getElementById('status').innerText.includes('TỰ ĐỘNG')")
                await send_frame()
                await browser.click_text('button','Tạm dừng')
                await browser.wait("document.getElementById('status').innerText.includes('LÁI TAY')")
                assert not session.auto_mode
                await browser.click_text('button','DỪNG KHẨN CẤP')
                await browser.wait("document.getElementById('message').innerText.includes('Đã dừng khẩn cấp')")
                assert session.outcome=='stopped'
                assert engine.state_dict()['active_command']=='STOP'
                assert not browser.errors
                await browser.screenshot(ARTIFACTS/'screenshots/pc-monitor-synthetic-browser.png')
                output=ARTIFACTS/'test_reports'
                output.mkdir(exist_ok=True)
                (output/'phone_hil_synthetic_log.json').write_text(json.dumps(exported,indent=2),encoding='utf-8')
                record={'timestamp':datetime.now(UTC).isoformat(),'status':'PASS',
                        'type':'browser_automation_synthetic_frames','physical_camera':'NOT RUN',
                        'physical_robot':'NOT RUN','actions':['upload rendered JPEG','calibrate','AUTO','camera feedback','E-STOP'],
                        'final_arena_command':engine.state_dict()['active_command'],
                        'commands_sent':exported['commands_sent'],'browser_errors':browser.errors,
                        'vietnamese_errors':translated,
                        'camera_profile_requested':hd_profile,
                        'roi_client':{'status':'PASS','full_bytes':full_bytes,'roi_bytes':roi_bytes,
                            'full_refresh_ms':session.roi_config.full_refresh_ms,
                            'fallback':'ROI missing -> STOP -> fresh global -> reacquire'},
                        'pc_monitor':{'status':'PASS','preview_without_camera_or_upload':True,
                            'actions':['GET preview','Reset','calibrate','AUTO','pause','E-STOP'],
                            'screenshot':'artifacts/screenshots/pc-monitor-synthetic-browser.png'},
                        'screenshot':'artifacts/screenshots/phone-hil-synthetic-browser.png'}
                (output/'phone_hil_browser.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
                print(json.dumps(record,indent=2))
                await browser.command('Browser.close')


def main():
    candidates=[Path(os.environ.get(name,''))/tail for name in ('PROGRAMFILES','PROGRAMFILES(X86)')
                for tail in ('Google/Chrome/Application/chrome.exe','Microsoft/Edge/Application/msedge.exe')]
    executable=next((p for p in candidates if p.is_file()),None)
    if executable is None:
        raise RuntimeError('Chrome/Edge not found')
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        port=listener.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix='phone-hil-browser-',dir=ARTIFACTS,ignore_cleanup_errors=True) as profile:
        if not Path(profile).resolve().is_relative_to(ARTIFACTS.resolve()):
            raise RuntimeError('Browser profile must remain inside project artifacts')
        log=ARTIFACTS/'test_reports/phone-browser-startup.log'
        with log.open('w',encoding='utf-8') as stream:
            process=subprocess.Popen([str(executable),'--headless=new','--no-first-run',
                '--no-default-browser-check','--remote-debugging-address=127.0.0.1',
                f'--remote-debugging-port={port}',f'--user-data-dir={profile}','about:blank'],
                stdout=stream,stderr=stream,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                deadline=time.monotonic()+20
                while True:
                    try:
                        with urlopen(f'http://127.0.0.1:{port}/json',timeout=1):
                            break
                    except OSError:
                        if time.monotonic()>=deadline:
                            raise
                        time.sleep(.2)
                asyncio.run(verify(port))
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)


if __name__=='__main__':
    main()
