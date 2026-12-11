"""Run and record actual software quality gates; never connect to hardware."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    directory = ROOT / "artifacts/test_reports"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = directory / stamp
    run_dir.mkdir(exist_ok=False)
    env = {**os.environ, "PYTHONPATH": str(ROOT/"src"), "PYTHONIOENCODING": "utf-8"}
    commands = {
        "pytest": ["-m","pytest","-p","no:cacheprovider","-q",f"--junitxml={run_dir/'pytest.xml'}"],
        "lint": ["-m","ruff","check","src","tests"],
        "doctor": ["-m","maze_robot","doctor"],
        "demo": ["-m","maze_robot","demo","--json"],
        "sim": ["-m","maze_robot","sim"],
        "compile": ["-m","compileall","-q","src","tests"],
    }
    records = {}
    for name,args in commands.items():
        proc=subprocess.run([sys.executable,*args],cwd=ROOT,env=env,capture_output=True,
                            text=True,encoding="utf-8",timeout=300,check=False)
        output=proc.stdout+proc.stderr
        (run_dir/f"{name}.txt").write_text(output,encoding="utf-8")
        records[name]={"command":[sys.executable,*args],"exit_code":proc.returncode,
                       "status":"PASS" if proc.returncode==0 else "FAIL",
                       "stdout":str((run_dir/f"{name}.txt").relative_to(ROOT))}
        print(f"{name}: {records[name]['status']}",flush=True)
    boundary_issues=[]
    for path in (ROOT/"src/maze_robot").rglob("*.py"):
        component=path.relative_to(ROOT/"src/maze_robot").parts[0]
        forbidden={"core":("planning","rl","sim","vision","hardware","integration","app","control"),
                   "planning":("vision","hardware","integration","app"),
                   "rl":("vision","hardware","integration","app"),
                   "vision":("rl","hardware","integration","app")}.get(component,())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules=[node.module or ""] if isinstance(node,ast.ImportFrom) else (
                [alias.name for alias in node.names] if isinstance(node,ast.Import) else [])
            if any(module==f"maze_robot.{name}" or module.startswith(f"maze_robot.{name}.")
                   for name in forbidden for module in modules):
                boundary_issues.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    pytest_output=(run_dir/"pytest.txt").read_text(encoding="utf-8")
    passed=re.search(r"(\d+) passed\b",pytest_output)
    skipped=re.search(r"(\d+) skipped\b",pytest_output)
    record={"timestamp":datetime.now(UTC).isoformat(),"type":"executed_software_checks",
            "tests_passed":int(passed[1]) if passed else 0,
            "tests_skipped":int(skipped[1]) if skipped else 0,
            "lint":records["lint"]["status"],"doctor":records["doctor"]["status"],
            "commands":records,"import_boundary":{"status":"FAIL" if boundary_issues else "PASS",
                                                     "issues":boundary_issues},
            "physical_validation":"NOT RUN - pending camera/robot/firmware",
            "manual_ui_signoff":"NOT RUN",
            "source_sha256":{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (ROOT/"src").rglob("*.py")}}
    encoded=json.dumps(record,ensure_ascii=False,indent=2)
    (run_dir/"summary.json").write_text(encoded,encoding="utf-8")
    (directory/"latest.json").write_text(encoded,encoding="utf-8")
    return int(any(r["status"]!="PASS" for r in records.values()) or bool(boundary_issues)
               or record["tests_skipped"]>0)


if __name__=="__main__":
    raise SystemExit(main())
