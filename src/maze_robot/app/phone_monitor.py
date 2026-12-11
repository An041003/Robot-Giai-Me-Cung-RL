"""PC viewer/controller for the existing phone stream; never opens a camera."""
import json

from maze_robot.integration.hil_display import DISPLAY_MESSAGES

PHONE_MONITOR_HTML = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Camera điện thoại — PA3</title>
<style>
:root {color-scheme:dark;--bg:#0f1419;--panel:#171f27;--border:#2a3542;--text:#e8eef5;--muted:#93a4b8;--accent:#22c55e;--danger:#ef4444;}
* {box-sizing:border-box;} body {margin:0;padding:16px;background:var(--bg);color:var(--text);font:14px system-ui,sans-serif;}
header {display:flex;align-items:center;justify-content:space-between;gap:16px;}
h1 {font-size:18px;margin:0;} p {line-height:1.5;margin:8px 0;color:var(--muted);}
button,input,select {font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:8px 12px;}
button {cursor:pointer;} button:focus-visible,input:focus-visible,select:focus-visible {outline:2px solid var(--accent);outline-offset:2px;}
.primary {background:var(--accent);color:#07140b;border-color:var(--accent);}
.danger {background:var(--danger);color:white;border-color:var(--danger);font-weight:700;}
.controls {display:flex;flex-wrap:wrap;gap:8px;margin:12px 0;}
#preview {display:block;width:100%;height:calc(100vh - 320px);min-height:240px;object-fit:contain;background:var(--panel);border:1px solid var(--border);border-radius:6px;}
#status {line-height:1.6;margin:8px 0;} #message {min-height:24px;margin:8px 0;} #connection {color:var(--muted);}
details {margin-top:12px;border-top:1px solid var(--border);padding-top:12px;} summary {cursor:pointer;}
.fields {display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0;} label {display:flex;flex-direction:column;gap:4px;} input,select {width:100%;min-width:0;}
@media(max-width:520px) {header{align-items:flex-start;flex-direction:column;gap:8px;} body{padding:12px;} .fields{grid-template-columns:1fr;}}
</style></head><body>
<header><h1>Camera điện thoại</h1><button class="danger" onclick="monitorPost('/api/emergency_stop',{})">DỪNG KHẨN CẤP</button></header>
<p>Kẹp điện thoại cố định, bật camera trên điện thoại. Trang PC chỉ xem luồng đó; không dùng webcam PC.</p>
<div class="controls">
 <button onclick="monitorPost('/api/reset',{reset_arena:true})">Reset lượt</button>
 <button onclick="monitorPost('/api/calibrate',{})">Hiệu chuẩn 4 góc</button>
 <button class="primary" onclick="monitorPost('/api/mode',{auto:true})">Chạy tự động</button>
 <button onclick="monitorPost('/api/mode',{auto:false})">Tạm dừng</button>
</div>
<div id="connection" role="status">Đang kết nối…</div>
<div id="status">Chưa có trạng thái camera.</div>
<img id="preview" alt="Ảnh mới nhất từ camera điện thoại, kèm marker và trạng thái điều khiển">
<div id="message" role="status"></div>
<p>Đặt cửa sổ này cạnh Arena. Camera chỉ lấy vùng Arena và đủ marker 0, 1, 2, 3; tránh quay cả cửa sổ preview này.</p>
<details><summary>Điều kiện lượt chạy — lưu trước khi chạy tự động</summary>
 <div class="fields">
  <label>Điều kiện<select id="condition"><option value="clean">Bình thường</option><option value="slip_drift">Trượt bánh / lệch hướng</option><option value="slip_drift_push">Trượt / lệch và đẩy</option><option value="occlusion_push">Che khuất và đẩy</option></select></label>
  <label>Seed / mã lượt<input id="seed" type="number" value="7"></label>
  <label>Protocol ID (nếu đã có)<input id="protocol"></label>
  <label>Nhãn lượt<input id="trial" placeholder="Ví dụ: 15x15-co-dinh-01"></label>
 </div><button onclick="saveMetadata()">Lưu điều kiện</button>
</details>
<script>
const labels = __HIL_VI_MESSAGES__;
const preview = document.getElementById('preview');
const message = document.getElementById('message');
let lastFrame = -1, lastCameraFrame = -1, lastFrameAt = 0, loadingImage = false;
function vi(code) {
 return (code || '').startsWith('preview:') ? 'Xem trước: ' + vi(code.slice(8)) : (labels[code] || 'Chưa có mô tả');
}
preview.onload = () => {loadingImage=false;};
preview.onerror = () => {loadingImage=false;lastFrame=-1;};
async function refresh() {
 try {
  const response = await fetch('/api/state',{cache:'no-store',signal:AbortSignal.timeout(4000)});
  if (!response.ok) throw new Error('state_unavailable');
  const s = await response.json();
  if (s.frame_count !== lastCameraFrame) {lastCameraFrame=s.frame_count;lastFrameAt=Date.now();}
  const previewFrame = s.tracking ? s.tracking.preview_frame_count : s.frame_count;
  if (previewFrame !== lastFrame && previewFrame > 0) {
   if (!loadingImage) {loadingImage=true;lastFrame=previewFrame;preview.src='/api/overlay.jpg?frame='+previewFrame;}
  }
  document.getElementById('connection').textContent = !s.frame_count ? 'Chờ ảnh — hãy bật camera trên điện thoại.'
   : Date.now()-lastFrameAt > 2500 ? 'Ảnh không cập nhật — kiểm tra điện thoại, màn hình khóa và Wi-Fi.'
   : 'Đang nhận camera điện thoại · '+s.fps+' FPS';
  const t=s.telemetry;
  document.getElementById('status').textContent = (s.calibrated ? 'Đã hiệu chuẩn' : 'Chưa hiệu chuẩn')
   +' · Markers: '+((s.markers_found || []).join(', ') || 'Không thấy')
   +' · '+(s.auto_mode ? 'TỰ ĐỘNG' : 'LÁI TAY')
   +(t ? ' · '+vi(t.state)+' · '+vi(t.reason) : '')
   +(s.tracking ? ' · '+(s.tracking.last_frame_kind==='roi'
     ? 'ROI cập nhật; nền toàn khung '+s.tracking.full_background_age_s+'s' : 'Ảnh toàn khung') : '');
 } catch {document.getElementById('connection').textContent='Mất kết nối server. Đang thử kết nối lại…';}
 finally {setTimeout(refresh,250);}
}
async function monitorPost(path,body) {
 try {
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:AbortSignal.timeout(4000)});
  const data=await response.json();
  if (!response.ok || data.ok===false) {message.textContent='Lỗi: '+(data.error_message || 'Không thực hiện được thao tác.');return;}
  const success={'/api/reset':'Đã Reset lượt; log cũ vẫn được giữ.','/api/calibrate':'Đã hiệu chuẩn bốn góc.','/api/mode':'Đã cập nhật chế độ điều khiển.','/api/emergency_stop':'Đã dừng khẩn cấp.','/api/run_metadata':'Đã lưu điều kiện thực nghiệm.'};
  message.textContent=success[path] || 'Đã thực hiện thao tác.';
 } catch {message.textContent='Không gửi được lệnh. Hãy kiểm tra kết nối server.';}
}
function saveMetadata() {
 monitorPost('/api/run_metadata',{condition:document.getElementById('condition').value,
  noise_seed:Number(document.getElementById('seed').value),protocol_id:document.getElementById('protocol').value.trim(),
  trial_label:document.getElementById('trial').value.trim()});
}
refresh();
</script></body></html>
""".replace("__HIL_VI_MESSAGES__", json.dumps(DISPLAY_MESSAGES, ensure_ascii=False))
