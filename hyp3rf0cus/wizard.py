"""Isolated W1z4rDV1510n brain-only sessions. User supplies the binary."""

import base64, http.client, json, os, re, socket, subprocess, time
from pathlib import Path


def enc(s):
    return base64.urlsafe_b64encode(s.encode()).decode().rstrip("=")


def setup(folder, pools=None):
    pools = pools or ["input", "decision"]
    if len(set(pools)) != len(pools) or any(
        not re.fullmatch(r"[a-z][a-zA-Z0-9_]{0,39}", p) for p in pools
    ):
        raise ValueError("Invalid or duplicate pool name")
    identity = 'name = "hyp3rf0cus"\nversion = "0.1.0"\nbinding_emergence_threshold = 3\nmoment_history_window = 64\n'
    for i, name in enumerate(pools, 1):
        identity += f"""
[[pools]]
id = {i}
name = "{name}"
kind = "{'Action' if i==len(pools) else 'SensoryInput'}"
prototype = "byte-passthrough"
atom_encoding_prefix = "{name}"
frame_rate = 1
recent_atoms_window = 4096
max_concept_member_count = {1 if i==len(pools) else 12}
concept_emergence_threshold = 3
decay_rate = 0.00002
prune_floor = 0.001
"""
    (folder / "identity.toml").write_text(identity)
    folder_name = json.dumps(folder.as_posix(), ensure_ascii=False)[1:-1]
    (folder / "deployment.toml").write_text(f"""instance_id = "hyp3rf0cus"
identity_path = "{folder_name}/identity.toml"
data_dir = "{folder_name}/brain"
[resource_budget]
max_resident_bytes = 134217728
max_neurons = 250000
max_propagation_steps = 16
max_learning_steps_per_second = 1000
""")
    return dict(
        W1Z4RD_NODE_BRAIN_DIR=str(folder / "brain"),
        W1Z4RDV1510N_DATA_DIR=str(folder / "node"),
        W1Z4RD_BRAIN_IDENTITY=str(folder / "identity.toml"),
        W1Z4RD_BRAIN_DEPLOYMENT=str(folder / "deployment.toml"),
        TOKIO_WORKER_THREADS="1",
        RAYON_NUM_THREADS="1",
    )


def session(folder, task, deadline, pools, executable):
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "LD_LIBRARY_PATH",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LANG",
        }
    }
    env.update(setup(folder, pools))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with (folder / "node.log").open("ab") as log:
        proc = subprocess.Popen(
            [
                str(Path(executable).resolve(strict=True)),
                "brain-api",
                "--addr",
                f"127.0.0.1:{port}",
            ],
            env=env,
            cwd=folder,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        httpc = http.client.HTTPConnection("127.0.0.1", port, timeout=20)

        def call(route, payload=None):
            if time.monotonic() > deadline or proc.poll() is not None:
                raise RuntimeError("Node ended or timeout")
            httpc.request(
                "GET" if payload is None else "POST",
                "/brain/" + route,
                None if payload is None else json.dumps(payload),
                {"Content-Type": "application/json"},
            )
            response = httpc.getresponse()
            raw = response.read()
            if response.status != 200:
                raise RuntimeError((route, response.status, raw[:150]))
            result = json.loads(raw)
            if result.get("error"):
                raise RuntimeError(result["error"])
            return result

        try:
            for i in range(80):
                try:
                    stats = call("stats")

                    break
                except ConnectionRefusedError:
                    httpc.close()
                    time.sleep(0.05)
            else:
                raise TimeoutError("No brain")
            return task(call)
        finally:
            httpc.close()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=4)


def query(call, key, label=None, *, action_pool):
    streams = [
        dict(pool_id=i, frame=enc(v)) for i, v in enumerate(key, 1) if v is not None
    ]
    if label is not None:
        reply = call(
            "consolidate/multi",
            dict(streams=streams, outcome_pool=action_pool, outcome_frame=enc(label)),
        )
        if not reply.get("consolidated"):
            raise RuntimeError(reply)
        return
    reply = call("predict/multi", dict(streams=streams, target_pool=action_pool))
    token = reply.get("answer") or ""
    decoded = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode()
    return decoded if decoded in ("Y", "N") else ""
