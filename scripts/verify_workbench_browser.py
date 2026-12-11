"""Local browser evidence for the UI; creates one genuine simulation experiment.

Run with .venv Python while Streamlit is serving http://127.0.0.1:8501.
Uses an isolated headless Chrome/Edge profile and the installed websockets
package. It never connects to hardware or modifies existing experiment reports.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import os
import socket
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

import websockets

PROJECT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT / "artifacts"


class Browser:
    def __init__(self, connection):
        self.connection = connection
        self.sequence = 0
        self.errors = []

    async def command(self, method, params=None):
        self.sequence += 1
        sequence = self.sequence
        await self.connection.send(json.dumps({"id": sequence, "method": method,
                                               "params": params or {}}))
        while True:
            response = json.loads(await self.connection.recv())
            if response.get("method") == "Runtime.exceptionThrown":
                self.errors.append(response["params"]["exceptionDetails"])
            if response.get("id") == sequence:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response.get("result", {})

    async def evaluate(self, expression):
        result = await self.command("Runtime.evaluate", {"expression": expression,
                                    "awaitPromise": True, "returnByValue": True})
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    async def wait(self, expression):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if await self.evaluate(f"Boolean(document.body) && ({expression})"):
                return
            await asyncio.sleep(0.2)
        output = ARTIFACTS / "test_reports"
        output.mkdir(parents=True, exist_ok=True)
        state = await self.evaluate("""({text:document.body.innerText,
            inputs:Array.from(document.querySelectorAll('input')).map(e=>({type:e.type,
                checked:e.checked,disabled:e.disabled,aria:e.getAttribute('aria-label')}))})""")
        (output / "browser-last-state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
        await self.screenshot(output / "browser-last-state.png")
        raise TimeoutError(f"Browser state not reached: {expression}")

    async def click_text(self, selector, text):
        point = await self.evaluate(f"""(() => {{
            const element = Array.from(document.querySelectorAll({json.dumps(selector)}))
                .find(e => e.innerText.trim() === {json.dumps(text)});
            if (!element) throw new Error('Missing control: ' + {json.dumps(text)});
            element.scrollIntoView({{block:'center'}});
            const bounds=element.getBoundingClientRect();
            return {{x:bounds.x+bounds.width/2,y:bounds.y+bounds.height/2}};
        }})()""")
        await self.command("Input.dispatchMouseEvent", {"type":"mousePressed", **point,
                                                       "button":"left", "clickCount":1})
        await self.command("Input.dispatchMouseEvent", {"type":"mouseReleased", **point,
                                                       "button":"left", "clickCount":1})

    async def screenshot(self, path):
        await asyncio.sleep(0.5)
        result = await self.command("Page.captureScreenshot", {"format": "png"})
        path.write_bytes(base64.b64decode(result["data"]))


def browser_targets(port):
    with urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as response:
        return json.load(response)


async def verify(port, replay_only=False, evaluation_only=False):
    targets = await asyncio.to_thread(browser_targets,port)
    page = next(target for target in targets if target["type"] == "page")
    screenshots = ARTIFACTS / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    before = set((ARTIFACTS / "experiments").rglob("report.json"))
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=20_000_000) as connection:
        browser = Browser(connection)
        await browser.command("Page.enable")
        await browser.command("Runtime.enable")
        await browser.command("Emulation.setDeviceMetricsOverride", {
            "width": 1600, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
        await browser.command("Page.navigate", {"url": "http://127.0.0.1:8501"})
        await browser.wait("document.body.innerText.includes('Lần chạy đã lưu')")
        await browser.screenshot(screenshots / "project-overview.png")
        if evaluation_only:
            await browser.click_text('[role="tab"]', "Thực nghiệm & PA3")
            await browser.wait("document.body.innerText.includes('Đánh giá BFS / A* / RL')")
            await browser.screenshot(screenshots / "part-a-evaluation.png")
            label = await browser.evaluate("""(() => {
                const s=Array.from(document.querySelectorAll('summary')).find(e=>e.innerText.includes('4 biểu đồ'));
                if (!s) throw new Error('Missing figures expander');
                s.scrollIntoView({block:'center'}); const r=s.getBoundingClientRect();
                return {x:r.x+r.width/2,y:r.y+r.height/2}; })()""")
            for kind in ('mousePressed','mouseReleased'):
                await browser.command('Input.dispatchMouseEvent',{'type':kind,**label,'button':'left','clickCount':1})
            await browser.wait("Array.from(document.images).filter(i=>i.naturalWidth>1000).length >= 4")
            await browser.evaluate("Array.from(document.querySelectorAll('summary')).find(e=>e.innerText.includes('4 biểu đồ')).scrollIntoView({block:'start'})")
            await browser.screenshot(screenshots / "part-a-figures.png")
            if browser.errors:
                raise AssertionError(browser.errors)
            evidence={'timestamp':datetime.now(UTC).isoformat(),'status':'PASS',
                'type':'browser_automation','story':'Open evaluation tab -> measured tables -> expand 4 actual figures',
                'browser_errors':browser.errors,'hardware':'NOT RUN',
                'screenshots':['artifacts/screenshots/part-a-evaluation.png','artifacts/screenshots/part-a-figures.png']}
            (ARTIFACTS/'test_reports/browser_evaluation.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
            print(json.dumps(evidence,indent=2))
            await browser.command('Browser.close')
            return
        await browser.click_text('[role="tab"]', "Kết quả đã lưu")
        await browser.wait("document.body.innerText.includes('Xem lại đường đi')")
        await browser.click_text("button", "Đánh giá lại policy")
        await browser.wait("document.body.innerText.includes('Bước policy đã đi')")
        await browser.click_text("label", "Tự động phát")
        await browser.wait(r"""(() => { const match = document.body.innerText.match(/Bước (\d+)\/(\d+) · Ô hiện tại/);
            return match && Number(match[1]) > 0; })()""")
        await browser.click_text("label", "Tự động phát")
        await browser.evaluate("""Array.from(document.querySelectorAll('h4'))
            .find(e => e.innerText.includes('Xem lại đường đi')).scrollIntoView({block:'start'})""")
        await browser.screenshot(screenshots / "saved-result-replay.png")
        report = None
        if not replay_only:
            await browser.click_text('[role="tab"]', "Thử nghiệm mới")
            await browser.click_text("button", "Huấn luyện & lưu kết quả")
            await browser.wait("document.body.innerText.includes('Đã lưu 1 lần chạy')")
            after = set((ARTIFACTS / "experiments").rglob("report.json"))
            created = sorted(after - before)
            if len(created) != 1:
                raise AssertionError(f"Expected one new persisted run, got {len(created)}")
            report = json.loads(created[0].read_text(encoding="utf-8"))
            if len(report["evaluations"]) != 3 or not created[0].with_name("policy.json").exists():
                raise AssertionError("Experiment output is incomplete")
            await browser.screenshot(screenshots / "new-experiment.png")
        await browser.click_text('[role="tab"]', "Tiến độ")
        await browser.wait("document.body.innerText.includes('Tiến độ theo sản phẩm')")
        await browser.evaluate("window.scrollTo(0,0)")
        await browser.screenshot(screenshots / "project-progress.png")
        if browser.errors:
            raise AssertionError(f"Browser runtime errors: {browser.errors}")
        evidence = {"timestamp": datetime.now(UTC).isoformat(), "url": "http://127.0.0.1:8501",
                    "status": "PASS", "type": "browser_automation",
                    "story": "Overview -> autoplay/evaluate -> progress" if replay_only else
                             "Overview -> autoplay/evaluate -> train -> persist -> progress",
                    "runs_before": len(before),
                    "runs_after": len(set((ARTIFACTS / "experiments").rglob("report.json"))),
                    "created_run_id": report["run_id"] if report else None,
                    "autoplay_verified": True, "browser_errors": browser.errors,
                    "screenshots": [str(path.relative_to(PROJECT)) for path in screenshots.glob("*.png")]}
        output = ARTIFACTS / "test_reports"
        output.mkdir(parents=True, exist_ok=True)
        (output / ("browser_replay.json" if replay_only else "browser_ui.json")).write_text(
            json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence, ensure_ascii=True, indent=2))
        with contextlib.suppress(Exception):
            await browser.command("Browser.close")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    candidates = []
    for name in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
        if os.environ.get(name):
            root = Path(os.environ[name])
            candidates.extend([root / "Google/Chrome/Application/chrome.exe",
                               root / "Microsoft/Edge/Application/msedge.exe"])
    executable = next((path for path in candidates if path.exists()), None)
    if executable is None:
        raise RuntimeError("Chrome/Edge not found")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    ARTIFACTS.mkdir(exist_ok=True)
    logs = ARTIFACTS / "test_reports"
    logs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="browser-check-", dir=ARTIFACTS,
                                      ignore_cleanup_errors=True) as profile:
        if not Path(profile).resolve().is_relative_to(ARTIFACTS.resolve()):
            raise RuntimeError("Browser profile must stay within artifacts")
        browser_log = (logs / "browser-startup.log").open("w", encoding="utf-8")
        process = subprocess.Popen([str(executable), "--headless=new", "--no-first-run",
            "--no-default-browser-check", "--remote-debugging-address=127.0.0.1",
            f"--remote-debugging-port={port}", f"--user-data-dir={profile}", "about:blank"],
            stdout=browser_log, stderr=browser_log, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    with urlopen(f"http://127.0.0.1:{port}/json", timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.2)
            asyncio.run(verify(port, replay_only=args.replay_only,evaluation_only=args.evaluation_only))
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)
            browser_log.close()


if __name__ == "__main__":
    main()
