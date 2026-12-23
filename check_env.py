"""Check the dependencies and GPU environment for either OHSDT implementation."""

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from importlib import import_module
from pathlib import Path


def check_package(name, *, optional=False):
    try:
        module = import_module(name)
    except (ImportError, OSError) as error:
        status = "OPTIONAL" if optional else "FAIL"
        print(f"[{status}] {name}: {error}")
        return None
    print(f"[OK] {name}: {module.__version__}")
    return module


def check_cuda(torch):
    if torch is None:
        return False
    print(f"CUDA version in PyTorch: {torch.version.cuda}")
    if torch.version.cuda is None or not torch.cuda.is_available():
        print("[FAIL] CUDA unavailable. Check the NVIDIA driver and GPU access.")
        return False
    print(f"[OK] CUDA: {torch.cuda.get_device_name(0)}")
    return True


def check_python_headers():
    include_dir = sysconfig.get_path("include")
    include_dirs = [include_dir]
    for variable in ("CPATH", "C_INCLUDE_PATH"):
        include_dirs.extend(os.environ.get(variable, "").split(os.pathsep))
    compiler = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    header = next((Path(path) / "Python.h" for path in include_dirs
                   if path and (Path(path) / "Python.h").is_file()), None)
    compiler_ok = compiler is not None and shutil.which(compiler) is not None
    if compiler_ok:
        print(f"[OK] C compiler: {compiler}")
    else:
        print("[FAIL] C compiler unavailable. Install build-essential on Ubuntu.")
    if header is None:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        print(f"[FAIL] Python.h not found in {include_dir}, CPATH or C_INCLUDE_PATH.")
        print(f"       Ubuntu: sudo apt install python{version}-dev")
        print("       For custom headers, add the include directories to CPATH.")
        return False
    if not compiler_ok:
        print(f"Python headers found: {header}")
        return False

    # Check the complete header tree, including architecture-specific headers.
    result = subprocess.run(
        [compiler, "-I", include_dir, "-x", "c", "-fsyntax-only", "-"],
        input="#include <Python.h>\n", text=True, capture_output=True,
    )
    if result.returncode != 0:
        print(f"[FAIL] Python headers at {header} cannot be compiled.")
        print(result.stderr.strip())
        return False
    print(f"[OK] Python headers: {header}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", choices=("torch", "triton"), nargs="?", default="triton",
        help="implementation to check (default: triton)",
    )
    args = parser.parse_args()

    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    numpy = check_package("numpy")
    torch = check_package("torch")
    cuda_ok = check_cuda(torch)
    missing_packages = numpy is None or torch is None
    ready = numpy is not None and cuda_ok

    if args.backend == "triton":
        triton = check_package("triton")
        missing_packages = missing_packages or triton is None
        check_package("scipy", optional=True)
        headers_ok = check_python_headers()
        ready = ready and triton is not None and headers_ok
        if cuda_ok:
            capability = torch.cuda.get_device_capability(0)
            if capability < (7, 5):
                print(f"[FAIL] Compute capability {capability} is below 7.5.")
                ready = False
            else:
                print(f"[OK] Compute capability: {capability[0]}.{capability[1]}")
            if ready:
                from ohsdt_triton._triton import check_triton

                try:
                    check_triton("cuda:0")
                except RuntimeError as error:
                    print(f"[FAIL] {error}")
                    ready = False
                else:
                    print("[OK] Triton CUDA backend")

    if not ready:
        if missing_packages:
            print(f"Install Python dependencies: python -m pip install -r "
                  f"ohsdt_{args.backend}/requirements.txt")
        print("Environment check failed. Resolve the checks above.")
        return 1
    print(f"[OK] Environment ready for ohsdt_{args.backend}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
