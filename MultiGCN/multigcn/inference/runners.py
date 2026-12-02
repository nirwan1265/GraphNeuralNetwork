"""Concrete runners: local R, local Python, isolated Python, Docker."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .base import BaseRunner, RunnerError
from ..registry import AlgorithmSpec, Runtime

SCRIPTS_DIR = Path(__file__).parent / "scripts"


def _script_path(spec: AlgorithmSpec) -> Path:
    if spec.script is None:
        raise RunnerError(
            f"{spec.name} has no wrapper script - it runs as a container only.")
    p = SCRIPTS_DIR / spec.script
    if not p.exists():
        raise RunnerError(
            f"Wrapper script missing: {p}\n"
            f"Run `python -m multigcn.inference.vendor --geneci-path /path/to/GENECI` "
            f"to populate the vendored scripts."
        )
    return p


def _run(cmd, cwd=None, name="") -> None:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RunnerError(
            f"{name} exited with code {proc.returncode}.\n"
            f"--- command ---\n{' '.join(map(str, cmd))}\n"
            f"--- stderr ---\n{proc.stderr[-4000:]}"
        )


class RScriptRunner(BaseRunner):
    def available(self) -> bool:
        return shutil.which("Rscript") is not None

    def _execute(self, expression_file: Path, output_dir: Path) -> None:
        if not self.available():
            raise RunnerError(
                f"{self.spec.name} needs R, but `Rscript` is not on PATH.\n"
                f"Install R, then in R: {self.spec.install}"
            )
        script = _script_path(self.spec)
        cmd = ["Rscript", "--vanilla", str(script),
               str(expression_file), str(output_dir)]
        if self.params or self.time_series:
            cmd.append(self.params_json)
        if self.time_series:
            cmd.append(str(self.time_series))
        _run(cmd, cwd=SCRIPTS_DIR.parent, name=self.spec.name)


class PythonRunner(BaseRunner):
    def available(self) -> bool:
        return True

    def _execute(self, expression_file: Path, output_dir: Path) -> None:
        script = _script_path(self.spec)
        cmd = [sys.executable, str(script), str(expression_file), str(output_dir)]
        cmd += list(self.spec.extra_args)
        if self.time_series:
            cmd.append(str(self.time_series))
        if self.params:
            cmd.append(self.params_json)
        _run(cmd, name=self.spec.name)


class DockerRunner(BaseRunner):
    """
    For algorithms that only exist as containers: the MATLAB tools compiled
    against the MATLAB Compiler Runtime, the Julia tools, and anything whose
    dependencies cannot coexist with MultiGCN's.

    Images are pulled automatically on first use. Nothing to install by hand -
    Docker itself is the only prerequisite.
    """
    platform: str = "linux/amd64"

    def available(self) -> bool:
        return shutil.which("docker") is not None

    def workdir(self) -> str:
        """
        The image's WORKDIR, or '/' if it declares none.

        GENECI's containers are built to be invoked from their WORKDIR with
        *relative* arguments - the entrypoints are relative script paths, and
        several wrappers write to `./{output_folder}/GRN_X.csv`. Handing them
        an absolute '/data_out' makes that './/data_out', which resolves
        against the WORKDIR and does not exist. So mount inside the WORKDIR
        and pass a relative path, exactly as GENECI does.
        """
        proc = subprocess.run(
            ["docker", "image", "inspect", self.spec.docker_image,
             "--format", "{{.Config.WorkingDir}}"],
            capture_output=True, text=True)
        wd = proc.stdout.strip() if proc.returncode == 0 else ""
        return wd.rstrip("/") or ""

    def image_present(self) -> bool:
        proc = subprocess.run(
            ["docker", "image", "inspect", self.spec.docker_image],
            capture_output=True, text=True)
        return proc.returncode == 0

    def pull(self, quiet: bool = False) -> None:
        """
        Pull the image, streaming progress.

        `docker run` would pull implicitly, but it does so silently - a first
        run then looks like a multi-GB hang with no output. Pulling explicitly
        makes the wait legible and separates a download failure from an
        algorithm failure.
        """
        if self.image_present():
            return
        cmd = ["docker", "pull"]
        if self.platform:
            cmd += ["--platform", self.platform]
        cmd.append(self.spec.docker_image)

        if not quiet:
            print(f"    pulling {self.spec.docker_image} (first use only) ...")
        proc = subprocess.run(cmd, capture_output=quiet, text=True)
        if proc.returncode != 0:
            raise RunnerError(
                f"Could not pull {self.spec.docker_image}.\n"
                f"Check that Docker is running and you have network access.\n"
                + (proc.stderr[-2000:] if proc.stderr else "")
            )

    def _execute(self, expression_file: Path, output_dir: Path) -> None:
        if not self.available():
            raise RunnerError(
                f"{self.spec.name} runs as a container, but `docker` is not on "
                f"PATH. Install Docker Desktop and start it."
            )
        if not self.spec.docker_image:
            raise RunnerError(f"No docker_image registered for {self.spec.name}.")

        self.pull()

        work = output_dir / "_docker_in"
        work.mkdir(parents=True, exist_ok=True)
        staged = work / expression_file.name
        shutil.copyfile(expression_file, staged)

        # Mount relative to the image's WORKDIR and pass relative paths, so
        # that wrappers doing './{output_folder}' resolve correctly. See
        # workdir() for why absolute paths fail.
        wd = self.workdir()
        in_mount = f"{wd}/data_in"
        out_mount = f"{wd}/data_out"

        cmd = ["docker", "run", "--rm"]
        if self.platform:
            cmd += ["--platform", self.platform]
        cmd += [
            "-v", f"{work}:{in_mount}", "-v", f"{output_dir}:{out_mount}",
            self.spec.docker_image,
            f"data_in/{expression_file.name}", "data_out",
        ] + list(self.spec.extra_args)
        _run(cmd, name=self.spec.name)
        shutil.rmtree(work, ignore_errors=True)


class ApptainerRunner(DockerRunner):
    """
    Runs the same container images with Apptainer/Singularity, which HPC
    clusters provide instead of Docker. Images are pulled once to a .sif in
    $MULTIGCN_SIF_DIR (default ~/.cache/multigcn/sif; point it at scratch,
    MATLAB-runtime images are several GB).

    Apptainer does not apply the image's WORKDIR, and GENECI's wrappers need it
    (relative entrypoints, ./data_out). It is found by locating the
    entrypoint's relative script inside the image, or set explicitly with
    $MULTIGCN_CONTAINER_WORKDIR.
    """
    CANDIDATES = "/ /app /usr/src/app /home /opt /root /code /src /workdir /work"

    @staticmethod
    def executable():
        return shutil.which("apptainer") or shutil.which("singularity")

    def available(self) -> bool:
        return self.executable() is not None

    def sif(self) -> Path:
        import os
        d = Path(os.environ.get("MULTIGCN_SIF_DIR", "~/.cache/multigcn/sif")).expanduser()
        d.mkdir(parents=True, exist_ok=True)
        return d / (self.spec.docker_image.replace("/", "_").replace(":", "_") + ".sif")

    def pull(self, quiet: bool = False) -> None:
        """Make the .sif: from a `docker save` archive next to it
        (<name>.tar, no internet needed), else pulled from Docker Hub."""
        sif = self.sif()
        if sif.exists():
            return
        tar = sif.with_suffix(".tar")
        if tar.exists():
            if not quiet:
                print(f"    building {sif.name} from {tar.name} (offline) ...")
            _run([self.executable(), "build", str(sif), f"docker-archive://{tar}"],
                 name=f"build {sif.name}")
            return
        if not quiet:
            print(f"    pulling {self.spec.docker_image} -> {sif} (first use only) ...")
        try:
            _run([self.executable(), "pull", str(sif), f"docker://{self.spec.docker_image}"],
                 name=f"pull {self.spec.docker_image}")
        except RunnerError as e:
            raise RunnerError(
                f"{e}\nNo internet for Docker Hub? Save the image on a machine with "
                f"Docker (hpc/save_docker_images.sh) and copy it to {tar}.") from None

    def workdir(self) -> str:
        import os, shlex
        if os.environ.get("MULTIGCN_CONTAINER_WORKDIR"):
            return os.environ["MULTIGCN_CONTAINER_WORKDIR"].rstrip("/")
        exe, sif = self.executable(), str(self.sif())
        rs = subprocess.run([exe, "exec", sif, "cat", "/.singularity.d/runscript"],
                            capture_output=True, text=True).stdout
        tokens = []
        for line in rs.splitlines():
            if line.startswith(("OCI_ENTRYPOINT=", "OCI_CMD=")):
                val = line.split("=", 1)[1].strip().strip("'\"")
                try:
                    tokens += shlex.split(val)
                except ValueError:
                    tokens += val.split()
        rel = [t.strip("'\",[]") for t in tokens]
        rel = [t for t in rel if t and not t.startswith(("/", "-", "$"))
               and ("/" in t or t.endswith((".py", ".R", ".r", ".sh", ".jl")))]
        for t in rel:
            probe = (f'for d in {self.CANDIDATES}; do [ -e "$d/{t}" ] && {{ echo "$d"; exit 0; }}; done; '
                     f'p=$(find / -xdev -path "*/{t}" 2>/dev/null | head -1); '
                     f'[ -n "$p" ] && echo "${{p%/{t}}}"')
            out = subprocess.run([exe, "exec", sif, "sh", "-c", probe],
                                 capture_output=True, text=True).stdout.strip()
            if out:
                return out.splitlines()[0].rstrip("/")
        return ""

    def _execute(self, expression_file: Path, output_dir: Path) -> None:
        if not self.available():
            raise RunnerError(f"{self.spec.name} needs apptainer or singularity on PATH.")
        self.pull()
        work = output_dir / f"_container_in_{self.spec.name}"
        work.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(expression_file, work / expression_file.name)
        wd = self.workdir()
        cmd = [self.executable(), "run", "--cleanenv", "--writable-tmpfs",
               "--pwd", wd or "/",
               "--bind", f"{work}:{wd}/data_in", "--bind", f"{output_dir}:{wd}/data_out",
               str(self.sif()), f"data_in/{expression_file.name}", "data_out",
               ] + list(self.spec.extra_args)
        _run(cmd, name=self.spec.name)
        shutil.rmtree(work, ignore_errors=True)


def _container_runner(spec, params, time_series, platform):
    """Docker when it is installed, else Apptainer/Singularity (HPC)."""
    if shutil.which("docker") is None and ApptainerRunner.executable():
        return ApptainerRunner(spec, params, time_series)
    r = DockerRunner(spec, params, time_series)
    r.platform = platform
    return r


RUNNERS = {
    Runtime.R: RScriptRunner,
    Runtime.PYTHON: PythonRunner,
    Runtime.PYTHON_ISOLATED: DockerRunner,
    Runtime.DOCKER: DockerRunner,
}


def get_runner(spec: AlgorithmSpec, prefer_docker: bool = False,
               params=None, time_series=None,
               docker_platform: str = "linux/amd64") -> BaseRunner:
    if prefer_docker and spec.docker_image:
        return _container_runner(spec, params, time_series, docker_platform)
    cls = RUNNERS.get(spec.runtime)
    if cls is None:
        raise RunnerError(f"No runner for runtime {spec.runtime}")
    if cls is DockerRunner:
        return _container_runner(spec, params, time_series, docker_platform)
    return cls(spec, params, time_series)
