#!/usr/bin/env python3
"""Training launcher for the Go2 parkour task package.

Importing :mod:`mixcontroller_parkour` registers ``Isaac-Velocity-Parkour-S0-UnitreeGo2`` in the
Gym registry; everything after that is the stock Isaac Lab RL entrypoint, so all of its flags
(``--num_envs``, ``--max_iterations``, ``--seed``, ``--resume`` ...) work unchanged.

Usage (from the Isaac Lab root, no install step needed)::

    cd "/home/tc63/Issac Lab/IsaacLab-3.0" && \\
    ISAACSIM_ASSET_ROOT="https://assets.simready.cn/Assets/Isaac/6.2" \\
    PYTHONPATH="/home/tc63/Issac Lab/go2-mix-train/src" \\
    "/home/tc63/Issac Lab/go2-mix-train/tools/train_parkour.py" \\
        --rl_library rsl_rl --task Isaac-Velocity-Parkour-S0-UnitreeGo2 \\
        --num_envs 16 --max_iterations 2

The script also prepends ``<workspace>/src`` to ``sys.path`` itself, so the explicit ``PYTHONPATH``
is only needed for subprocesses that the launcher may spawn.

There is no ``--headless`` flag on this machine: Newton never opens a window, and the Isaac Sim
path is always launched headless (``--viz kit`` would open a viewport, which this host cannot do).

WSL2 note: NVIDIA's WSL driver ships CUDA and a D3D12 user-mode driver but *no* Vulkan ICD, so Kit
cannot create a GPU device and PhysX silently falls back to CPU while Isaac Lab still treats its
buffers as device memory -- every Warp kernel then dies with ``CUDA error 700``. When the PhysX
backend is selected and no NVIDIA ICD is installed, this script therefore points the Vulkan loader
at the Mesa ``dzn`` (Vulkan-on-D3D12) driver set up by ``tools/setup_wsl_vulkan_dzn.sh``. Set
``PARKOUR_VULKAN_DZN=0`` to bypass that, or install a real NVIDIA ICD and it is skipped
automatically.
"""

from __future__ import annotations

import glob
import os
import sys

# Warp bakes ``enable_backward`` into a module at import time, so it has to be set before anything
# that defines Warp kernels is imported. Isaac Lab's own train.py does the same and it roughly
# halves cold kernel-build time.
#
# Backend note: Isaac Sim ships ``omni.warp.core`` which provides its own ``warp`` package, and it is
# a different build from the pip ``warp-lang`` Isaac Lab pulls in (both binaries and both sha256s
# differ). With a working Vulkan ICD either build runs, but Kit loads its own extension either way,
# so the PhysX path imports Warp from the Kit extension to keep one runtime per process. Only the
# PhysX selection is affected -- the kitless Newton path keeps the pip build. Set
# ``PARKOUR_WARP_FROM_KIT=0`` to force the pip build.
def _wants_physx(argv: list[str]) -> bool:
    """True when the command line selects Isaac Sim as the physics backend."""
    for i, tok in enumerate(argv):
        if tok in ("--physics=isaacsim_physx", "physics=isaacsim_physx", "--physics=physx", "physics=physx"):
            return True
        if tok == "--physics" and i + 1 < len(argv) and argv[i + 1] in ("isaacsim_physx", "physx"):
            return True
    return False


# WSL2 has no NVIDIA Vulkan ICD: ``/usr/lib/wsl/lib`` carries CUDA plus a D3D12 user-mode driver and
# nothing for Vulkan. Kit's ``omni.gpu_foundation`` therefore fails to create a device, PhysX reports
# ``No CUDA context manager available; forcing CPU simulation``, and Isaac Lab keeps treating those
# host buffers as device arrays -- the first Warp kernel to touch one dies with ``CUDA error 700``.
# Mesa's ``dzn`` (Vulkan -> D3D12) exposes the real GPU through ``/dev/dxg`` and repairs the chain.
# The shared objects come from Arch packages; tools/setup_wsl_vulkan_dzn.sh stamps them with a
# ``$ORIGIN`` RUNPATH, so the loader resolves their siblings without touching LD_LIBRARY_PATH.


def _system_has_nvidia_vulkan_icd() -> bool:
    """True when the Vulkan loader already has an NVIDIA ICD installed."""
    icd_dir = "/usr/share/vulkan/icd.d"
    try:
        names = os.listdir(icd_dir)
    except OSError:
        return False
    for name in names:
        if "nvidia" not in name.lower():
            continue
        try:
            with open(os.path.join(icd_dir, name), "r", encoding="utf-8", errors="replace") as handle:
                if "nvidia" in handle.read().lower():
                    return True
        except OSError:
            continue
    return False


def _configure_wsl_vulkan(argv: list[str]) -> str | None:
    """Point the Vulkan loader at the Dozen ICD when this host has no NVIDIA one."""
    if not _wants_physx(argv):
        return None
    if os.environ.get("PARKOUR_VULKAN_DZN", "1").lower() in ("0", "false", "no"):
        return None
    if _system_has_nvidia_vulkan_icd():
        return None
    root = os.environ.get("PARKOUR_VULKAN_DZN_ROOT") or os.path.expanduser("~/.local/share/isaacsim-wsl-vulkan")
    icd_file = os.path.join(root, "dzn_icd.json")
    lib_dir = os.path.join(root, "lib")
    if not (os.path.isfile(icd_file) and os.path.isdir(lib_dir)):
        print(
            f"[parkour-vulkan] no dzn ICD at {icd_file} -- run tools/setup_wsl_vulkan_dzn.sh, "
            "otherwise Kit cannot create a GPU device and PhysX will fall back to CPU",
            flush=True,
        )
        return None
    # dzn reaches the GPU through dxcore/d3d12, and the D3D12 user-mode driver only finishes shader
    # compilation when it can dlopen libnvidia-gpucomp.so from /usr/lib/wsl/lib. Without that
    # directory on the search path the device looks present but is not usable, Kit creates no GPU
    # device, and PhysX falls back to CPU again. Both directories are needed.
    loader_dirs = (lib_dir, "/usr/lib/wsl/lib")
    current = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    missing = [d for d in loader_dirs if d not in current]
    os.environ["VK_ICD_FILENAMES"] = icd_file
    os.environ["VK_DRIVER_FILES"] = icd_file
    if missing:
        os.environ["LD_LIBRARY_PATH"] = ":".join(missing + current)
        # In-process is enough: the ICD JSON points at an absolute path and the dzn libraries carry
        # an $ORIGIN RUNPATH, so the Vulkan loader resolves their siblings without LD_LIBRARY_PATH.
        # An extra ``os.execve`` re-exec used to be done here; on this host it made Kit's
        # platform-info child exec fail with EACCES and the process died with SIGSEGV (exit 139)
        # even though the same environment exported from the shell worked. Keeping it in-process
        # removes that failure mode.
        print(f"[parkour-vulkan] in-process LD_LIBRARY_PATH={os.environ['LD_LIBRARY_PATH']}", flush=True)
    print(f"[parkour-vulkan] Vulkan ICD = Mesa Dozen (dzn) via D3D12: {icd_file}", flush=True)
    return root


_configure_wsl_vulkan(sys.argv)

_warp_root = None
if _wants_physx(sys.argv) and os.environ.get("PARKOUR_WARP_FROM_KIT", "1").lower() not in ("0", "false", "no"):
    _candidates = sorted(
        glob.glob(
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "..", "IsaacLab-3.0", ".venv", "lib", "python3.12", "site-packages",
                "isaacsim", "extscache", "omni.warp.core-*",
            )
        )
    )
    for _cand in _candidates:
        if os.path.isdir(os.path.join(_cand, "warp")):
            _warp_root = _cand
            sys.path.insert(0, _cand)
            break
if _warp_root is None:
    _warp_root = "pip"

import warp as wp  # noqa: E402

wp.config.enable_backward = False

# Warp's mempool allocator is required by the Newton backend (CUDA graph capture cannot allocate
# outside a pool). On the PhysX path the pool was only ever needed to get past the CPU-fallback
# breakage described above; with the Vulkan ICD in place the pool is not required, and keeping the
# opt-out is harmless. Set ``PARKOUR_WARP_MEMPOOL=1`` to keep the pool on the PhysX path too.
if _wants_physx(sys.argv) and os.environ.get("PARKOUR_WARP_MEMPOOL", "0").lower() not in ("1", "true", "yes"):
    wp.config.enable_mempools_at_init = False

print(f"[parkour-warp] warp imported from: {wp.__file__} (root={_warp_root})", flush=True)

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# assets: the official S3 bucket times out from here, the SimReady mirror does not
# The SimReady mirror (and Isaac Lab's built-in China endpoint) returns an HTML error page for
# these paths, which USD then tries to open as a layer; the official bucket works through a proxy.
os.environ.setdefault(
    "ISAACSIM_ASSET_ROOT",
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2",
)

import mixcontroller_parkour  # noqa: E402,F401  (registers the gym task)

from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Forward the command line to the unified Isaac Lab training entrypoint."""
    return run_train_cli(argv if argv is not None else sys.argv[1:])


def _recorded(argv: list[str] | None = None) -> int:
    # ``record`` writes the failing rank's traceback to the file torchrun reports as the root
    # cause; outside torchrun it is a no-op. Same wrapper Isaac Lab's train.py uses.
    from torch.distributed.elastic.multiprocessing.errors import record

    return record(main)(argv)


if __name__ == "__main__":
    raise SystemExit(_recorded())
