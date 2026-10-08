"""Respect the shared Vesuvius flock + donor-priority ownership protocol."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import signal
import uuid

def directory():
 return Path(os.environ.get("VESUVIUS_GPU_LEASE_DIR", str(Path.home()/".cache/vesuvius-gpu")))

def assert_owned():
 gate = json.loads((directory()/"donor-priority.json").read_text())
 token = os.environ.get("PHERC0175A_GPU_LEASE_TOKEN")
 if not token or gate.get("ownership_token") != token or gate.get("status") != "running":
  raise RuntimeError("Acquire the shared GPU lease before constructing or running an engine.")

@contextlib.contextmanager
def acquire():
 root = directory()
 root.mkdir(parents=True, exist_ok=True)
 gate = root/"donor-priority.json"
 if os.environ.get("PHERC0175A_GPU_LEASE_TOKEN"):
  assert_owned()
  yield
  return
 with (root/"exclusive.lock").open("a") as lock:
  try:
   fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
   raise RuntimeError("GPU lease is occupied. Coordinate with its owner; do not bypass or preempt it.") from None
  previous = json.loads(gate.read_text()) if gate.exists() else {"status":"released"}
  if previous.get("status") not in ("released", "complete", "cancelled"):
   raise RuntimeError(f"GPU gate is reserved by {previous.get('requester')}: {previous.get('status')}")
  token = str(uuid.uuid4())
  mine = dict(status="running", requester="pherc0175a-roi-comparison",
              request_id=token, ownership_token=token, pid=os.getpid(),
              reason="Explicitly requested optimized independent-tile inference")
  def publish(value):
   temporary = gate.with_name(gate.name+"."+token+".tmp")
   temporary.write_text(json.dumps(value, indent=2)+"\n")
   temporary.replace(gate)
  def interrupted(signum, frame): raise KeyboardInterrupt(f"received signal {signum}")
  old_handler = signal.signal(signal.SIGTERM, interrupted)
  os.environ["PHERC0175A_GPU_LEASE_TOKEN"] = token
  publish(mine)
  code = 1
  try:
   yield
   code = 0
  finally:
   current = json.loads(gate.read_text())
   if current.get("ownership_token") == token:
    publish(dict(mine, status="released", exit_code=code))
   os.environ.pop("PHERC0175A_GPU_LEASE_TOKEN", None)
   signal.signal(signal.SIGTERM, old_handler)
