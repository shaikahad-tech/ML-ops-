from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "deploy/scripts/blue-green.sh"

FAKE_KUBECTL = r"""#!/usr/bin/env python3
import json
import os
import re
import sys
from pathlib import Path

state_path = Path(os.environ["FAKE_KUBECTL_STATE"])
log_path = Path(os.environ["FAKE_KUBECTL_LOG"])
state = json.loads(state_path.read_text(encoding="utf-8"))
args = sys.argv[1:]
entry = {"args": args}


def fail():
    sys.exit(1)


def save():
    state_path.write_text(json.dumps(state), encoding="utf-8")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


if not args:
    fail()
operation = args[0]
if operation == "get":
    resource = args[1]
    if resource == "service":
        service = state["services"].get(args[2])
        if service is None:
            fail()
        if any("selector.color" in arg for arg in args):
            print(service["selector"].get("color", ""), end="")
        elif any("selector" in arg for arg in args):
            print(json.dumps(service["selector"]), end="")
    elif resource == "deployment":
        deployment = state["deployments"].get(args[2])
        if deployment is None:
            fail()
        if any(".spec.replicas" in arg for arg in args):
            print(deployment["replicas"], end="")
    elif resource == "endpoints":
        if state.get("endpoints"):
            print("10.0.0.1", end="")
    elif resource == "pods":
        for _ in range(state.get("pods_remaining", 0)):
            print("pod")
    elif resource == "hpa":
        for name in state.get("hpas", {}):
            print(f"hpa/{name}")
    elif resource.startswith("hpa/"):
        hpa = state.get("hpas", {}).get(resource.split("/", 1)[1])
        if hpa is None:
            fail()
        if any("scaleTargetRef.kind" in arg for arg in args):
            print("Deployment", end="")
        elif any("scaleTargetRef.name" in arg for arg in args):
            print(hpa["target"], end="")
        elif any(".apiVersion" in arg for arg in args):
            print("autoscaling/v2", end="")
        elif any(".kind" in arg for arg in args):
            print("HorizontalPodAutoscaler", end="")
        elif any(".spec" in arg for arg in args):
            print(json.dumps({"scaleTargetRef": {"name": hpa["target"], "kind": "Deployment"}}), end="")
        elif "yaml" in args:
            print(hpa["yaml"], end="")
    else:
        fail()
elif operation == "apply":
    if "-f" in args and args[args.index("-f") + 1] != "-":
        document = Path(args[args.index("-f") + 1]).read_text(encoding="utf-8")
    else:
        document = sys.stdin.read()
    payload = None
    if document.lstrip().startswith("{"):
        payload = json.loads(document)
        kind = payload["kind"]
        name = payload["metadata"]["name"]
    else:
        kind = re.search(r"(?m)^kind:\s*(\S+)", document).group(1)
        name = re.search(r"(?m)^  name:\s*(\S+)", document).group(1)
    entry.update(kind=kind, name=name)
    if kind == "Deployment":
        replicas = int(re.search(r"(?m)^  replicas:\s*(\d+)", document).group(1))
        state["deployments"][name] = {"replicas": replicas}
    elif kind == "Service":
        color = re.search(r"(?m)^    color:\s*(\w+)", document)
        state["services"][name] = {
            "selector": {"app": "mlops-api", "color": color.group(1) if color else ""}
        }
    elif kind == "HorizontalPodAutoscaler":
        if payload is not None:
            target = payload["spec"]["scaleTargetRef"]["name"]
        else:
            target = re.search(r"scaleTargetRef:\s*\n\s+name:\s*(\S+)", document).group(1)
        state.setdefault("hpas", {})[name] = {"target": target, "yaml": document}
    else:
        fail()
elif operation == "patch":
    name = args[2]
    payload = json.loads(args[args.index("-p") + 1])
    patch = payload["spec"]["selector"]
    selector = state["services"][name].setdefault("selector", {})
    for key, value in patch.items():
        if value is None:
            selector.pop(key, None)
        else:
            selector[key] = value
    entry["color"] = selector.get("color", "")
elif operation == "scale":
    name = args[2]
    replicas = int(next(arg.split("=", 1)[1] for arg in args if arg.startswith("--replicas=")))
    state["deployments"][name]["replicas"] = replicas
    entry.update(name=name, replicas=replicas)
elif operation == "delete":
    if args[1] == "deployment" and state.get("fail_delete_deployment"):
        entry["name"] = args[2]
        save()
        fail()
    if args[1].startswith("hpa/"):
        name = args[1].split("/", 1)[1]
        state.setdefault("hpas", {}).pop(name, None)
    else:
        name = args[2]
        state["deployments"].pop(name, None)
    entry["name"] = name
elif operation == "rollout":
    pass
else:
    fail()
save()
"""


def run_blue_green(tmp_path: Path, state: dict):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "kubectl"
    fake.write_text(FAKE_KUBECTL, encoding="utf-8")
    fake.chmod(0o755)
    state_path = tmp_path / "state.json"
    log_path = tmp_path / "calls.jsonl"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    log_path.touch()
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
            "FAKE_KUBECTL_STATE": str(state_path),
            "FAKE_KUBECTL_LOG": str(log_path),
            "DRAIN_TIMEOUT": "0",
            "ENDPOINT_TIMEOUT": "0",
            "ROLLOUT_TIMEOUT": "1s",
        }
    )
    result = subprocess.run(
        ["bash", str(SCRIPT), "1.2.3", "default"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    return result, json.loads(state_path.read_text(encoding="utf-8")), calls


def test_fresh_install_creates_healthy_deployment_before_service(tmp_path: Path):
    result, state, calls = run_blue_green(
        tmp_path, {"services": {}, "deployments": {}, "endpoints": True, "pods_remaining": 0}
    )

    assert result.returncode == 0, result.stderr
    applies = [call for call in calls if call["args"][0] == "apply"]
    assert [call["kind"] for call in applies] == ["Deployment", "Service"]
    assert state["services"]["mlops-api"]["selector"]["color"] == "blue"


def test_failed_cutover_restores_old_selector_without_scaling(tmp_path: Path):
    result, _state, calls = run_blue_green(
        tmp_path,
        {
            "services": {"mlops-api": {"selector": {"app": "mlops-api", "color": "blue"}}},
            "deployments": {"mlops-api-blue": {"replicas": 3}},
            "endpoints": False,
            "pods_remaining": 0,
        },
    )

    assert result.returncode != 0
    patches = [call["color"] for call in calls if call["args"][0] == "patch"]
    assert patches == ["green", "blue"]
    assert not any(call["args"][0] in {"scale", "delete"} for call in calls)


def test_drain_timeout_restores_traffic_and_old_replicas(tmp_path: Path):
    hpa_yaml = """apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: mlops-api-blue
spec:
  scaleTargetRef:
    name: mlops-api-blue
"""
    result, state, calls = run_blue_green(
        tmp_path,
        {
            "services": {"mlops-api": {"selector": {"app": "mlops-api", "color": "blue"}}},
            "deployments": {"mlops-api-blue": {"replicas": 3}},
            "endpoints": True,
            "pods_remaining": 1,
            "hpas": {"mlops-api-blue": {"target": "mlops-api-blue", "yaml": hpa_yaml}},
        },
    )

    assert result.returncode != 0
    patches = [call["color"] for call in calls if call["args"][0] == "patch"]
    assert patches == ["green", "blue"]
    scales = [(call["name"], call["replicas"]) for call in calls if call["args"][0] == "scale"]
    assert scales == [("mlops-api-blue", 0), ("mlops-api-blue", 3)]
    assert not any(
        call["args"][0] == "delete" and call["args"][1] == "deployment" for call in calls
    )
    assert state["hpas"]["mlops-api-blue"]["target"] == "mlops-api-blue"


def test_successful_drain_deletes_only_old_color(tmp_path: Path):
    result, state, calls = run_blue_green(
        tmp_path,
        {
            "services": {"mlops-api": {"selector": {"app": "mlops-api", "color": "blue"}}},
            "deployments": {"mlops-api-blue": {"replicas": 3}},
            "endpoints": True,
            "pods_remaining": 0,
        },
    )

    assert result.returncode == 0, result.stderr
    assert state["services"]["mlops-api"]["selector"]["color"] == "green"
    assert "mlops-api-blue" not in state["deployments"]
    assert any(call["args"][0] == "delete" for call in calls)


def test_legacy_rollback_removes_color_selector(tmp_path: Path):
    result, state, _calls = run_blue_green(
        tmp_path,
        {
            "services": {"mlops-api": {"selector": {"app": "mlops-api"}}},
            "deployments": {"mlops-api": {"replicas": 3}},
            "endpoints": False,
            "pods_remaining": 0,
        },
    )

    assert result.returncode != 0
    assert state["services"]["mlops-api"]["selector"] == {"app": "mlops-api"}
    assert state["deployments"]["mlops-api-blue"]["replicas"] == 0
    assert state["deployments"]["mlops-api"]["replicas"] == 3


def test_legacy_uncolored_deployment_is_migrated_after_healthy_cutover(tmp_path: Path):
    result, state, _calls = run_blue_green(
        tmp_path,
        {
            "services": {"mlops-api": {"selector": {"app": "mlops-api"}}},
            "deployments": {"mlops-api": {"replicas": 3}},
            "endpoints": True,
            "pods_remaining": 0,
        },
    )

    assert result.returncode == 0, result.stderr
    assert state["services"]["mlops-api"]["selector"]["color"] == "blue"
    assert "mlops-api" not in state["deployments"]
    assert state["deployments"]["mlops-api-blue"]["replicas"] == 3


def test_failed_final_delete_restores_previous_color(tmp_path: Path):
    result, state, _calls = run_blue_green(
        tmp_path,
        {
            "services": {"mlops-api": {"selector": {"app": "mlops-api", "color": "blue"}}},
            "deployments": {"mlops-api-blue": {"replicas": 3}},
            "endpoints": True,
            "pods_remaining": 0,
            "fail_delete_deployment": True,
        },
    )

    assert result.returncode != 0
    assert state["services"]["mlops-api"]["selector"]["color"] == "blue"
    assert state["deployments"]["mlops-api-blue"]["replicas"] == 3
