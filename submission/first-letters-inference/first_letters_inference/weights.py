"""Immutable model revisions; weights stay in the user's authenticated HF cache."""
import hashlib
import re
from pathlib import Path

SPECS = {
 "studio": dict(repo="paranke/vesuvius-814-841-9b-resunet-studio-20260926",
  revision="d4eba91a05cee6cb002b8bbc56765e529bc2f51b",
  sha256="ffffbf4fcb2f1eb91940a6899366cd0d22b2ea03987270d07dc2a205dbd91145"),
 "expanded9": dict(repo="paranke/vesuvius-expanded9-resunet",
  revision="82c1384eac36be4918e2775e288d629bcde59629",
  sha256="4865e1133e85be5943da8f2cd64afcf9fcfb1407d23a8624d8f7f44a6bee80da"),
 "youssef": dict(repo="YoussefMoNader/ink-8um-v8in",
  revision="d89166b41a3f5fad7749b3d7c0fdd1bd3695d844",
  sha256="3b94548d7f9ba9f99bc4b0ad8cafcec6d42585c06304e1bd11e47b5d0f88c4cd"),
}

def checkpoint(kind, supplied=None, *, expected_sha256=None):
 spec = SPECS[kind]
 if expected_sha256 is not None:
  if supplied is None:
   raise ValueError("A fine-tuned checkpoint requires an explicit local path and SHA256.")
  if not isinstance(expected_sha256,str) or re.fullmatch(r"[0-9a-fA-F]{64}",expected_sha256) is None:
   raise ValueError("Expected checkpoint SHA256 must contain exactly 64 hexadecimal characters.")
  expected_sha256 = expected_sha256.lower()
 else:
  expected_sha256 = spec["sha256"]
 if supplied is None:
  from huggingface_hub import hf_hub_download
  supplied = hf_hub_download(spec["repo"], "model.safetensors", revision=spec["revision"])
 path = Path(supplied).resolve(strict=True)
 h = hashlib.sha256()
 with path.open("rb") as f:
  for chunk in iter(lambda: f.read(8 << 20), b""): h.update(chunk)
 if h.hexdigest() != expected_sha256:
  raise ValueError(f"Wrong checkpoint for {kind}: expected SHA256 {expected_sha256}")
 return path
