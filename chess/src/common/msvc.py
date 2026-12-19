"""Windows x64 compiler setup for PyTorch Inductor."""

import os
from pathlib import Path
import shutil
import subprocess


def prepare_windows_msvc_environment():
    """Load the Visual Studio x64 compiler environment into this process."""
    if os.name != "nt":
        return

    # PyTorch's compiler probe decodes MSVC output using the active Windows
    # code page. Request English diagnostics to keep the output ASCII-safe.
    os.environ["VSLANG"] = "1033"

    if (
        shutil.which("cl.exe")
        and os.environ.get("VCToolsInstallDir")
        and os.environ.get("INCLUDE")
        and os.environ.get("LIB")
    ):
        return

    installer_candidates = []
    for variable in ("ProgramFiles(x86)", "ProgramFiles"):
        program_files = os.environ.get(variable)
        if program_files:
            installer_candidates.append(
                Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            )
    vswhere = next((path for path in installer_candidates if path.is_file()), None)
    if vswhere is None:
        if (
            shutil.which("cl.exe")
            and os.environ.get("INCLUDE")
            and os.environ.get("LIB")
        ):
            return
        raise RuntimeError(
            "torch.compile needs Microsoft C++ Build Tools. Install Visual Studio "
            "Build Tools with the Desktop development with C++ workload and the "
            "English (United States) language pack, then rerun training."
        )

    discovery = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    installation_path = next(
        (line.strip() for line in discovery.stdout.splitlines() if line.strip()),
        None,
    )
    if discovery.returncode != 0 or installation_path is None:
        raise RuntimeError(
            "torch.compile could not locate Visual Studio C++ Build Tools. "
            "Install the Desktop development with C++ workload and the English "
            "(United States) language pack, then rerun training."
        )

    devcmd = Path(installation_path) / "Common7" / "Tools" / "VsDevCmd.bat"
    if not devcmd.is_file():
        raise RuntimeError(
            f"Visual Studio developer setup script is missing: {devcmd}. "
            "Repair the Visual Studio C++ Build Tools installation."
        )

    command_shell = os.environ.get("COMSPEC", "cmd.exe")
    command = (
        f'"{command_shell}" /u /d /s /c '
        f'"call "{devcmd}" -no_logo -arch=x64 -host_arch=x64 >nul && set"'
    )
    environment_result = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-16-le",
        errors="replace",
        check=False,
    )
    if environment_result.returncode != 0:
        raise RuntimeError(
            "Visual Studio could not initialize its x64 C++ compiler environment. "
            "Open an x64 Native Tools Command Prompt and rerun training to inspect the setup."
        )

    for line in environment_result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            os.environ[key] = value
    os.environ["VSLANG"] = "1033"

    if not shutil.which("cl.exe") or not os.environ.get("INCLUDE") or not os.environ.get("LIB"):
        raise RuntimeError(
            "Visual Studio setup completed without exposing the x64 C++ compiler. "
            "Repair the Visual Studio C++ Build Tools installation."
        )
