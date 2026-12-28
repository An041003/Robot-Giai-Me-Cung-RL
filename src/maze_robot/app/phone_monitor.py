"""PC viewer/controller for the existing phone stream; never opens a camera."""
import json

from maze_robot.integration.hil_display import DISPLAY_MESSAGES

PHONE_MONITOR_HTML = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Camera điện thoại</title>
<style>
:root {
  color-scheme:dark;
  --bg:#0f1419; --panel:#171f27; --border:#2a3542; --text:#e8eef5; --muted:#93a4b8;
  --accent:#22c55e; --danger:#ef4444; --blue:#38bdf8;
}
* { box-sizing:border-box; font-family:system-ui,-apple-system,sans-serif; }
body { margin:0; background:var(--bg); color:var(--text); min-height:100vh; display:flex; flex-direction:column; font-size:14px; }
header {
  display:flex; align-items:center; justify-content:space-between; gap:12px;
  padding:10px 14px; background:var(--panel); border-bottom:1px solid var(--border);
}
.brand { display:flex; flex-direction:column; gap:2px; min-width:0; }
h1 { font-size:16px; font-weight:600; margin:0; line-height:1.2; }
#statusLine { font-size:12px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
main { flex:1; display:grid; grid-template-columns:1fr 270px; gap:12px; padding:12px; min-height:0; }
.screen-col { display:flex; flex-direction:column; gap:8px; min-width:0; min-height:0; }
.viewport {
  flex:1; min-height:240px; background:#090d11; border:1px solid var(--border);
  border-radius:8px; display:flex; align-items:center; justify-content:center; overflow:hidden;
}
#preview { display:block; width:100%; height:100%; max-height:calc(100vh - 118px); object-fit:contain; }
.bar { display:flex; align-items:center; justify-content:space-between; gap:12px; font-size:13px; min-height:22px; }
#message { color:var(--blue); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
#recDownload { color:var(--accent); text-decoration:none; font-weight:600; white-space:nowrap; display:none; }
#recDownload:hover { text-decoration:underline; }
.controls-col { display:flex; flex-direction:column; gap:10px; }
.panel {
  background:var(--panel); border:1px solid var(--border); border-radius:8px;
  padding:10px; display:flex; flex-direction:column; gap:8px;
}
.row { display:flex; gap:8px; align-items:center; }
.row > * { flex:1; min-width:0; }
button, input, select {
  font:inherit; font-size:13px; color:var(--text); background:#222d38;
  border:1px solid var(--border); border-radius:6px; padding:8px 10px;
  transition:background-color 150ms ease, border-color 150ms ease;
}
button { cursor:pointer; font-weight:600; }
button:hover { background:#2b3846; }
button:focus-visible, input:focus-visible, select:focus-visible { outline:2px solid var(--blue); outline-offset:1px; }
.primary { background:var(--accent); color:#07140b; border-color:var(--accent); }
.primary:hover { background:#1eb054; }
.danger { background:var(--danger); color:#fff; border-color:var(--danger); font-weight:700; }
.danger:hover { background:#dc2626; }
.estop { padding:9px 14px; font-size:13px; white-space:nowrap; flex-shrink:0; }
.rec-active { background:var(--danger); color:#fff; border-color:var(--danger); }
.rec-active:hover { background:#dc2626; }
.dpad { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
.dpad button { padding:11px 6px; touch-action:none; user-select:none; }
.speed-row { display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:12px; color:var(--muted); }
.speed-row input { width:72px; padding:5px 8px; }
@media (max-width:860px) {
  main { grid-template-columns:1fr; padding:10px; }
  #preview { max-height:46vh; }
  .viewport { min-height:200px; }
}
</style></head><body>
<header>
  <div class="brand">
    <h1>Camera điện thoại</h1>
    <div id="statusLine">Đang kết nối…</div>
  </div>
  <button class="danger estop" onclick="emergencyStop()">DỪNG KHẨN CẤP</button>
</header>

<main>
  <section class="screen-col">
    <div class="viewport">
      <img id="preview" alt="Ảnh trực tiếp từ camera điện thoại">
    </div>
    <div class="bar">
      <span id="message" role="status">Sẵn sàng</span>
      <a id="recDownload" href="/api/recording/latest" download>Tải video</a>
    </div>
  </section>

  <aside class="controls-col">
    <div class="panel">
      <button id="btnRecord" onclick="toggleRecord()">● Ghi hình</button>
    </div>

    <div class="panel">
      <select id="planner" aria-label="Thuật toán" onchange="monitorPost('/api/mode',{planner:this.value})">
        <option value="qlearning">Q-Learning (RL)</option>
        <option value="bfs">BFS (Baseline)</option>
        <option value="astar">A* (Baseline)</option>
      </select>
      <div class="row">
        <button onclick="monitorPost('/api/calibrate',{})">Hiệu chuẩn</button>
        <button onclick="monitorPost('/api/reconstruct',{})">Dựng Map</button>
      </div>
      <div class="row">
        <button class="primary" onclick="stopContinuousDrive(false); monitorPost('/api/mode',{auto:true})">Tự động</button>
        <button onclick="stopContinuousDrive(false); monitorPost('/api/mode',{auto:false})">Tạm dừng</button>
      </div>
      <button onclick="stopContinuousDrive(false); monitorPost('/api/reset',{reset_arena:true})">Reset</button>
    </div>

    <div class="panel">
      <div class="dpad">
        <div></div>
        <button id="btnForward"
          onpointerdown="startHoldDrive('FORWARD', event)" onpointerup="stopHoldDrive(true)"
          onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
          oncontextmenu="return false">TIẾN</button>
        <div></div>
        <button id="btnLeft"
          onpointerdown="startHoldDrive('LEFT', event)" onpointerup="stopHoldDrive(true)"
          onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
          oncontextmenu="return false">TRÁI</button>
        <button class="danger" onclick="manual('STOP')">DỪNG</button>
        <button id="btnRight"
          onpointerdown="startHoldDrive('RIGHT', event)" onpointerup="stopHoldDrive(true)"
          onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
          oncontextmenu="return false">PHẢI</button>
        <div></div>
        <button id="btnBackward"
          onpointerdown="startHoldDrive('BACKWARD', event)" onpointerup="stopHoldDrive(true)"
          onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
          oncontextmenu="return false">LÙI</button>
        <div></div>
      </div>
      <div class="speed-row">
        <label for="turnSpeed">Tốc độ xoay (W/A/S/D · Space)</label>
        <input id="turnSpeed" type="number" min="0.15" max="0.65" step="0.05" value="0.40" />
      </div>
    </div>
  </aside>
</main>

<script>
const labels = __HIL_VI_MESSAGES__;
const preview = document.getElementById('preview');
const message = document.getElementById('message');
const btnRecord = document.getElementById('btnRecord');
const recDownload = document.getElementById('recDownload');
let lastFrame = -1, lastCameraFrame = -1, lastFrameAt = 0, loadingImage = false, recordingActive = false;

function vi(code) {
  return (code || '').startsWith('preview:') ? 'Xem trước: ' + vi(code.slice(8)) : (labels[code] || 'Chưa có mô tả');
}
function formatDuration(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}
function updateRecordUI(rec) {
  if (!rec) return;
  recordingActive = Boolean(rec.active);
  btnRecord.classList.toggle('rec-active', recordingActive);
  btnRecord.textContent = recordingActive ? '■ Dừng ghi ' + formatDuration(rec.duration_s) : '● Ghi hình';
  if (rec.last_filename) {
    recDownload.style.display = 'inline';
    recDownload.textContent = 'Tải ' + rec.last_filename;
    recDownload.download = rec.last_filename;
  } else {
    recDownload.style.display = 'none';
  }
}

preview.onload = () => { loadingImage = false; };
preview.onerror = () => { loadingImage = false; lastFrame = -1; };

async function refresh() {
  try {
    const response = await fetch('/api/state', {cache:'no-store', signal:AbortSignal.timeout(4000)});
    if (!response.ok) throw new Error('state_unavailable');
    const s = await response.json();
    if (s.frame_count !== lastCameraFrame) { lastCameraFrame = s.frame_count; lastFrameAt = Date.now(); }
    const previewFrame = s.tracking ? s.tracking.preview_frame_count : s.frame_count;
    if (previewFrame !== lastFrame && previewFrame > 0 && !loadingImage) {
      loadingImage = true; lastFrame = previewFrame; preview.src = '/api/overlay.jpg?frame=' + previewFrame;
    }
    if (s.planner) document.getElementById('planner').value = s.planner;
    const markers = (s.markers_found || []).join(', ') || '--';
    const stateText = s.telemetry ? vi(s.telemetry.state) : (s.calibrated ? 'Đã hiệu chuẩn' : 'Chờ ảnh');
    const stale = s.frame_count > 0 && (Date.now() - lastFrameAt > 2500);
    document.getElementById('statusLine').textContent = stale
      ? 'Mất ảnh · Markers: ' + markers + ' · ' + stateText
      : s.fps + ' FPS · Markers: ' + markers + ' · ' + (s.auto_mode ? 'TỰ ĐỘNG' : 'LÁI TAY') + ' · ' + stateText;
    updateRecordUI(s.recording);
  } catch {
    document.getElementById('statusLine').textContent = 'Mất kết nối server…';
  } finally {
    setTimeout(refresh, 80);
  }
}

async function monitorPost(path, body) {
  try {
    const response = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body), signal:AbortSignal.timeout(4000)});
    const data = await response.json();
    if (!response.ok || data.ok === false) {
      message.textContent = 'Lỗi: ' + (data.error_message || 'Không thực hiện được thao tác.');
      return;
    }
    if (data.recording) updateRecordUI(data.recording);
    const success = {
      '/api/reset':'Đã đặt lại.',
      '/api/calibrate':'Đã hiệu chuẩn bốn góc.',
      '/api/reconstruct':'Đã dựng bản đồ.',
      '/api/mode':'Đã cập nhật chế độ.',
      '/api/manual':'Đã gửi lệnh.',
      '/api/emergency_stop':'Đã dừng khẩn cấp.',
      '/api/record': (data.recording && data.recording.active) ? 'Đang ghi video…' : 'Đã lưu video.'
    };
    message.textContent = success[path] || 'Đã thực hiện.';
  } catch {
    message.textContent = 'Không gửi được lệnh.';
  }
}

function toggleRecord() { monitorPost('/api/record', {action: recordingActive ? 'stop' : 'start'}); }
function emergencyStop() { stopContinuousDrive(false); monitorPost('/api/emergency_stop', {}); }

let driveTimer = null, driveBusy = false, activeDriveCmd = null;
function setManualButtons(cmd) {
  const f = document.getElementById('btnForward');
  const b = document.getElementById('btnBackward');
  const l = document.getElementById('btnLeft');
  const r = document.getElementById('btnRight');
  if (f) f.classList.toggle('primary', cmd === 'FORWARD');
  if (b) b.classList.toggle('primary', cmd === 'BACKWARD');
  if (l) l.classList.toggle('primary', cmd === 'LEFT');
  if (r) r.classList.toggle('primary', cmd === 'RIGHT');
}
function stopContinuousDrive(sendStop = true) {
  const wasRunning = driveTimer !== null || activeDriveCmd !== null;
  if (driveTimer !== null) { clearInterval(driveTimer); driveTimer = null; }
  driveBusy = false;
  activeDriveCmd = null;
  setManualButtons(null);
  if (sendStop && wasRunning) monitorPost('/api/manual', {cmd:'STOP', speed:0, duration_ms:0});
}
async function sendDriveKeepAlive() {
  if (driveBusy || !activeDriveCmd) return;
  const cmd = activeDriveCmd;
  driveBusy = true;
  const isTurn = (cmd === 'LEFT' || cmd === 'RIGHT');
  const turnInput = document.getElementById('turnSpeed');
  const speed = isTurn ? Math.min(0.65, Math.max(0.15, Number(turnInput ? turnInput.value : 0.40) || 0.40)) : 0.45;
  const duration_ms = isTurn ? 300 : 350;
  try {
    const response = await fetch('/api/manual', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({cmd, speed, duration_ms}), signal:AbortSignal.timeout(3000)});
    const data = await response.json();
    if (!response.ok || data.ok === false) {
      stopContinuousDrive(false);
      message.textContent = 'Lỗi: ' + (data.error_message || 'Không gửi được lệnh.');
    }
  } catch {
    stopContinuousDrive(false);
    message.textContent = 'Mất kết nối; robot tự dừng theo watchdog.';
  } finally {
    driveBusy = false;
  }
}
function startHoldDrive(cmd, ev) {
  if (ev && ev.preventDefault) ev.preventDefault();
  if (activeDriveCmd === cmd) return;
  stopContinuousDrive(false);
  activeDriveCmd = cmd;
  setManualButtons(cmd);
  driveTimer = setInterval(sendDriveKeepAlive, (cmd === 'FORWARD' || cmd === 'BACKWARD') ? 160 : 140);
  sendDriveKeepAlive();
}
function stopHoldDrive(sendStop = true) {
  if (activeDriveCmd !== null) stopContinuousDrive(sendStop);
}
function manual(cmd) {
  stopContinuousDrive(false);
  if (cmd === 'STOP') { monitorPost('/api/manual', {cmd:'STOP', speed:0, duration_ms:0}); return; }
  startHoldDrive(cmd);
}
document.addEventListener('visibilitychange', () => { if (document.hidden) stopContinuousDrive(true); });
window.addEventListener('blur', () => { stopContinuousDrive(true); });
window.addEventListener('beforeunload', () => { stopContinuousDrive(true); });
document.addEventListener('keydown', (e) => {
  if (['INPUT','SELECT','TEXTAREA'].includes((e.target && e.target.tagName) || '')) return;
  if (e.repeat) return;
  const k = e.key.toLowerCase();
  if (k === 'w' || e.key === 'ArrowUp') { e.preventDefault(); startHoldDrive('FORWARD'); }
  else if (k === 's' || e.key === 'ArrowDown') { e.preventDefault(); startHoldDrive('BACKWARD'); }
  else if (k === 'a' || e.key === 'ArrowLeft') { e.preventDefault(); startHoldDrive('LEFT'); }
  else if (k === 'd' || e.key === 'ArrowRight') { e.preventDefault(); startHoldDrive('RIGHT'); }
  else if (e.key === ' ') { e.preventDefault(); manual('STOP'); }
});
document.addEventListener('keyup', (e) => {
  const k = e.key.toLowerCase();
  if ((k === 'w' || e.key === 'ArrowUp') && activeDriveCmd === 'FORWARD') { e.preventDefault(); stopHoldDrive(true); }
  else if ((k === 's' || e.key === 'ArrowDown') && activeDriveCmd === 'BACKWARD') { e.preventDefault(); stopHoldDrive(true); }
  else if ((k === 'a' || e.key === 'ArrowLeft') && activeDriveCmd === 'LEFT') { e.preventDefault(); stopHoldDrive(true); }
  else if ((k === 'd' || e.key === 'ArrowRight') && activeDriveCmd === 'RIGHT') { e.preventDefault(); stopHoldDrive(true); }
});
refresh();
</script></body></html>
""".replace("__HIL_VI_MESSAGES__", json.dumps(DISPLAY_MESSAGES, ensure_ascii=False))
